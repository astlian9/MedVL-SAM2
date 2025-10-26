import logging
import os
from typing import Literal
import pandas as pd
import torch
from mmengine import print_log
from PIL import Image
from torch.utils.data import Dataset
import numpy as np
from scipy import sparse
from xtuner.registry import BUILDER
import copy
import ast
import json
import random

import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode

from .term_dictionary import term_dict


SEG_QUESTIONS = [
    "Can you segment the {class_name} in this image?",
    "Please segment {class_name} in this image.",
    "What is {class_name} in this image? Please respond with segmentation mask.",
    "What is {class_name} in this image? Please output segmentation mask.",

    "Can you segment the {class_name} in this image?",
    "Please segment {class_name} in this image?",
    "What is {class_name} in this image? Please respond with segmentation mask",
    "What is {class_name} in this image? Please output segmentation mask",

    "Could you provide a segmentation mask for the {class_name} in this image?",
    "Please identify and segment the {class_name} in this image.",
    "Where is the {class_name} in this picture? Please respond with a segmentation mask.",
    "Can you highlight the {class_name} in this image with a segmentation mask?",

    "Could you provide a segmentation mask for the {class_name} in this image?",
    "Please identify and segment the {class_name} in this image.",
    "Where is the {class_name} in this picture? Please respond with a segmentation mask?",
    "Can you highlight the {class_name} in this image with a segmentation mask?",
]

ANSWER_LIST = [
    "It is [SEG].",
    "Sure, [SEG].",
    "Sure, it is [SEG].",
    "Sure, the segmentation result is [SEG].",
    "[SEG].",
]

DES_QUESTIONS=[
            "{} Please answer and segment.",
            "{} Please output segmentation mask and answer.",
            "{} Please answer and segment based on the above description.",
            "{} Please answer and segment based on the above definition.",
            "{} Can you answer and segment it based on the above description or definition.",
            "{} Please output segmentation mask and answer based on the above description or definition.",
            "{} Please segment accordingly.",
            "{} Please provide segmentation and answer according to it.",
            "{} Now, segment it and provide your answer.",
            "{} Please segment and provide your response.",
            "{} Can you segment it accordingly?",
            "Description: {} Please answer and segment based on the above description.",
            "Definition: {} Please answer and segment based on the above definition.",
            "Description: {} Can you answer and segment it based on the above description or definition.",
            "Definition: {} Please output segmentation mask and answer based on the above description or definition.",
            "Provided description: {} Please segment accordingly.",
            "Given definition: {} Please provide segmentation and answer according to it.",
            "The description provided is: {} Now, segment it and provide your answer.",
            "Based on the provided definition: {} Please segment and provide your response.",
            "Describing the object as: {} Can you segment it accordingly?",
            "Defining it as: {} Now, segment and provide your answer.",
        ]

DES_ANSWERS=[
            "The target is {} and the segmentation mask is [SEG].",
            "The category is {} and the mask is [SEG].",
            "It is {}, [SEG].",
            "{}, [SEG]",
            "Identified as {}, here is the segmentation: [SEG].",
            "Categorized as {}, the segmentation is: [SEG].",
            "The class is {}, and the corresponding segmentation is: [SEG].",
            "Regarding the classification, it is {}, and the segmentation is: [SEG].",
            "Classified as {}, here's the segmentation: [SEG].",
            "The label assigned is {}, and the associated segmentation is: [SEG].",
            "Category: {}, segmentation: [SEG].",
            "It's classified as {}, with the segmentation: [SEG].",
        ]

class M3DSegDataset_eval(Dataset):
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)
    IMG_CONTEXT_TOKEN = '<IMG_CONTEXT>'
    IMG_START_TOKEN = '<img>'
    IMG_END_TOKEN = '</img>'

    FAST_IMG_CONTEXT_TOKEN = '<FAST_IMG_CONTEXT>'
    FAST_IMG_START_TOKEN = '<fast_img>'
    FAST_IMG_END_TOKEN = '</fast_img>'

    def __init__(self,
                 image_folder,
                 tag,
                 mode='Testing',
                 refer=False,
                 extra_image_processor=None,
                 select_number=5,
                 sampled_frames=32,
                 max_length=2048,
                 lazy=True,
                 repeats=1,
                 special_tokens=None,
                 frame_contiguous_sample=False,
                 use_fast=False,
                 arch_type: Literal['intern_vl', 'qwen'] = 'intern_vl',
                 preprocessor=None,
                 # only work if use_fast = True
                 n_fast_images=50,
                 fast_pool_size=4,
                 fast_token_after_question=False,
    ):
        assert lazy is True
        self.image_folder = image_folder
        self.mode = mode
        self.refer = refer
        json_data_path = os.path.join(self.image_folder,tag, f'{tag}.json')
        with open(json_data_path, 'r') as file:
            self.json_data = json.load(file)

        self.select_number = select_number #class number
        self.sampled_frames = sampled_frames #slices number
        self.lazy = lazy
        if self.mode == 'Training':
            self.videos = self.json_data['train']
        if self.mode == 'Testing':
            self.videos = self.json_data['test']
        self.json_data['labels'].pop('0',None)
        self.max_length = max_length



        self.arch_type = arch_type
        if self.arch_type == 'qwen':
            self.IMG_CONTEXT_TOKEN = '<|image_pad|>'
            self.IMG_START_TOKEN = '<|vision_start|>'
            self.IMG_END_TOKEN = '<|vision_end|>'
        elif self.arch_type == 'llava':
            self.IMG_CONTEXT_TOKEN = '<image>'
            self.IMG_START_TOKEN = ''
            self.IMG_END_TOKEN = ''

        if extra_image_processor is not None:
            self.extra_image_processor = BUILDER.build(extra_image_processor)
        self.down_ratio = 1
        self.repeats = repeats

        self._system = ''

        self.downsample_ratio = 0.5
        if self.arch_type == 'llava':
            self.downsample_ratio = 1
        self.image_size = 448
        if self.arch_type == 'llava':
            self.image_size = 336
        patch_size = 14
        self.patch_token = int((self.image_size // patch_size) ** 2 * (self.downsample_ratio ** 2))
        if self.arch_type == 'qwen':
            self.patch_token = 1

        if preprocessor is None:
            self.transformer = T.Compose([
                T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
                T.Resize((self.image_size, self.image_size), interpolation=InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(mean=self.IMAGENET_MEAN, std=self.IMAGENET_STD)
            ])
            self.preprocessor = None
        else:
            self.transformer = None
            self.preprocessor = BUILDER.build(preprocessor)



        self.use_fast = use_fast
        self.n_fast_images = n_fast_images
        self.fast_pool_size = fast_pool_size

        self.frame_contiguous_sample = frame_contiguous_sample

        # for visualization debug
        self.save_folder = './work_dirs/video_debug/'
        self.cur_number = 0

        # exist_thr
        self.exist_thr = 8
        self.fast_token_after_question = fast_token_after_question
        if self.fast_token_after_question:
            assert self.use_fast

        print("M3D Seg dataset, include {} items.".format(len(self.videos)))

    def __len__(self):
        return len(self.videos) * len(self.json_data['labels'].keys())

    @property
    def modality_length(self):
        length_list = []
        for data_dict in self.videos:
            cur_len = 500
            length_list.append(cur_len)
        return length_list

    def real_len(self):
        return len(self.videos)

    def prepare_text(self, n_frames, select_class_objects, num_image_tokens=64, n_fast_images=50):

        if self.use_fast and not self.fast_token_after_question:
            fast_frame_token_str = f'{self.FAST_IMG_START_TOKEN}' \
                          f'{self.FAST_IMG_CONTEXT_TOKEN * n_fast_images * self.fast_pool_size * self.fast_pool_size}' \
                          f'{self.FAST_IMG_END_TOKEN}' + '\n'
        else:
            fast_frame_token_str = ''

        frame_token_str = f'{self.IMG_START_TOKEN}' \
                          f'{self.IMG_CONTEXT_TOKEN * num_image_tokens}' \
                          f'{self.IMG_END_TOKEN}'
        if self.fast_token_after_question:
            assert self.use_fast
            after_question_str = f'{self.FAST_IMG_START_TOKEN}' \
                          f'{self.FAST_IMG_CONTEXT_TOKEN * n_fast_images * self.fast_pool_size * self.fast_pool_size}' \
                          f'{self.FAST_IMG_END_TOKEN}'
        else:
            after_question_str = ''

        questions = []
        if self.refer == False:
            class_data = self.json_data['labels']
            key = list(self.json_data['labels'].keys())[select_class_objects]
            exp = class_data[key]
            question_template = random.choice(SEG_QUESTIONS)
            question =  '<image>' + '\n'+question_template.format(class_name=exp.lower())
        if self.refer == True:
            class_data = self.json_data['labels']
            key = list(self.json_data['labels'].keys())[select_class_objects]
            exp = class_data[key]
            question_template = random.choice(DES_QUESTIONS)
            question = '<image>' + '\n' + question_template.format(random.choice(term_dict[exp.lower()]))
        return {'conversation': question}

    def __getitem__(self, index):
        select_class_index = index % len(self.json_data['labels'].keys())
        index = index // len(self.json_data['labels'].keys())
        selected_video_objects = self.videos[index] # dict of image and mask ids for current video
        # class_objects = copy.deepcopy(self.json_data['labels'])
        # class_objects.pop('0',None)
        # assert len(class_objects.keys()) == self.json_data['label'] -1
        # if len(class_objects.keys()) >= self.select_number:
        #     select_class_index = np.random.choice(list(class_objects.keys()), self.select_number, replace=False)
        # else:
        #     select_class_index = np.random.choice(list(class_objects.keys()), self.select_number, replace=True)
        image_path = os.path.join(self.image_folder,selected_video_objects['image'])
        mask_path = os.path.join(self.image_folder,selected_video_objects['label'])
        image_3d = np.load(image_path)
        image_min = image_3d.min()
        image_max = image_3d.max()
        image_3d = (image_3d - image_min) / (image_max - image_min)
        allmatrix_sp = sparse.load_npz(mask_path)
        gt_shape = ast.literal_eval(mask_path.split('.')[-2].split('_')[-1])
        mask_3d = allmatrix_sp.toarray().reshape(gt_shape).astype(np.uint8)
        video_length = image_3d.shape[3]

        data_dict = {}
        data_dict['index'] = index
        data_dict['video_id'] = selected_video_objects['image']
        data_dict['exp_id'] = select_class_index
        text_dict = self.prepare_text(self.sampled_frames, select_class_index)
        data_dict['text_prompt'] = text_dict['conversation']

        mask = []
        for i in range(mask_3d.shape[-1]):
            if np.sum(mask_3d[select_class_index,:,:, i]) > 0:
                break
        starting_frame_nonzero = i
        for j in reversed(range(mask_3d.shape[-1])):
            if np.sum(mask_3d[select_class_index,:,:, j]) > 0:
                break
        ending_frame_nonzero = j + 1
        # if starting_frame_nonzero< ending_frame_nonzero:
        #     selected_frame_indexes = list(range(starting_frame_nonzero,ending_frame_nonzero))
        # if  starting_frame_nonzero ==  ending_frame_nonzero:
        #     selected_frame_indexes=[starting_frame_nonzero]
        # if starting_frame_nonzero > ending_frame_nonzero:
        #     selected_frame_indexes = list(range(video_length))
        if (starting_frame_nonzero > ending_frame_nonzero -32) & (starting_frame_nonzero+32 <= video_length):
            selected_frame_indexes = list(range(starting_frame_nonzero, starting_frame_nonzero+32))
        if (starting_frame_nonzero > ending_frame_nonzero -32) & (starting_frame_nonzero+32 > video_length):
            selected_frame_indexes = list(range(ending_frame_nonzero-32, ending_frame_nonzero))
        if starting_frame_nonzero <= ending_frame_nonzero -32:
            selected_frame_indexes = list(range(starting_frame_nonzero, ending_frame_nonzero))
        # selected_frame_indexes = list(range(starting_frame_nonzero, ending_frame_nonzero))
        data_dict['frames'] = selected_frame_indexes
        data_dict['length'] = len(selected_frame_indexes)

        for j in selected_frame_indexes:
            mask.append(copy.deepcopy(mask_3d[select_class_index,:,:,j]))
        data_dict['masks'] = np.stack(mask,axis=0)
        data_dict['images_folder'] = image_path
        # assert 'images' in data_dict.keys()
        pixel_values = []
        for i in selected_frame_indexes:
            frame_image = (image_3d[0,:,:,i]*255).astype(np.uint8)
            ori_width= frame_image.shape[0]
            ori_height = frame_image.shape[1]
            frame_image = Image.fromarray(np.stack([frame_image,frame_image,frame_image], axis=-1))
            pixel_values.append(frame_image)
        data_dict['images'] = pixel_values
        data_dict['ori_width'] = ori_width
        data_dict['ori_height'] = ori_height
        data_dict['type'] = 'video'
        return data_dict

