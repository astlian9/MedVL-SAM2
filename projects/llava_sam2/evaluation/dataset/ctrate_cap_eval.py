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
import torch.nn.functional as F

import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
import nibabel as nib


FINDINGS_QUESTIONS = [
    "Can you provide a caption consists of findings for this medical image?",
    "Describe the findings of the medical image you see.",
    "Please caption this medical scan with findings.",
    "What is the findings of this image?",
    "Describe this medical scan with findings.",
    "Please write a caption consists of findings for this image.",
    "Can you summarize with findings the images presented?",
    "Please caption this scan with findings.",
    "Please provide a caption consists of findings for this medical image.",
    "Can you provide a summary consists of findings of this radiograph?",
    "What are the findings presented in this medical scan?",
    "Please write a caption consists of findings for this scan.",
    "Can you provide a description consists of findings of this medical scan?",
    "Please caption this medical scan with findings.",
    "Can you provide a caption consists of findings for this medical scan?"
]

IMPRESSIONS_QUESTIONS = [
    "Describe the impressions of the medical image you see.",
    "Please provide your impression of this medical CT scan.",
    "What is the impressions of this image?",
    "Describe this medical scan with impressions.",
    "Please write a caption consists of impressions for this image.",
    "Can you summarize with impressions the images presented?",
    "Can you provide a summary consists of impressions of this radiograph?",
    "What are the impressions presented in this medical scan?",
    "Can you provide a description consists of impressions of this CT scan?",
]

ANSWER_LIST = [
    "It is [SEG].",
    "Sure, [SEG].",
    "Sure, it is [SEG].",
    "Sure, the segmentation result is [SEG].",
    "[SEG].",
]

class CTRATECAPDataset_eval(Dataset):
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
                 vqa_file,
                 question_type='Findings',
                 mode='Testing',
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
                 n_fast_images=50,
                 fast_pool_size=4,
                 fast_token_after_question=False,
    ):
        assert lazy is True
        self.image_folder = image_folder
        self.mode = mode
        self.question_type=question_type
        self.videos = pd.read_csv(vqa_file)
        if self.mode=='Training':
            self.videos = self.videos.iloc[:100]
        self.videos['Impressions_EN'] = self.videos['Impressions_EN'].fillna('Not given.')
        self.videos['Findings_EN'] = self.videos['Findings_EN'].fillna('Not given.')

        self.select_number = select_number
        self.sampled_frames = sampled_frames
        self.lazy = lazy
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

        print("M3D VQA close end Test dataset, include {} items.".format(len(self.videos)))

    def __len__(self):
        return len(self.videos)

    @property
    def modality_length(self):
        length_list = []
        for data_dict in self.videos:
            cur_len = 500
            length_list.append(cur_len)
        return length_list

    def real_len(self):
        return len(self.videos)

    def prepare_text(self, selected_sample, n_frames=32, num_image_tokens=16, n_fast_images=50):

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
        if self.question_type == 'Findings':
            question = random.choice(FINDINGS_QUESTIONS)
            question = '<image>' + '\n'+question #+ ' ' + choices

            answer = selected_sample['Findings_EN']
        if self.question_type == 'Impressions':
            question = random.choice(IMPRESSIONS_QUESTIONS)
            question = '<image>' + '\n'+question #+ ' ' + choices

            answer = selected_sample['Impressions_EN']
        return {'conversation': question,'answer': answer}

    def __getitem__(self, index):
        selected_video_objects = self.videos.iloc[index]# dict of image and mask ids for current video
        image_name = selected_video_objects['VolumeName']
        image_ids = image_name.split('_')
        image_majorfolder = image_ids[0] + '_' + image_ids[1]
        image_subfolder = image_ids[0] + '_' + image_ids[1] + '_' + image_ids[2]
        image_path = os.path.join(self.image_folder, image_majorfolder, image_subfolder, image_name)
        raw_image = nib.load(image_path)
        image_3d = raw_image.get_fdata()
        image_min = image_3d.min()
        image_max = image_3d.max()
        image_3d = (image_3d - image_min) / (image_max - image_min) #(H, W, D)
        img_temp = torch.from_numpy(np.stack([image_3d, image_3d, image_3d], axis=0))
        img_temp = img_temp.permute(0, 3, 1, 2).unsqueeze(0)
        img_temp = F.interpolate(img_temp, size=(32, 448, 448), mode='trilinear', align_corners=False)
        image_3d = img_temp.permute(0, 2, 3, 4, 1).squeeze(0).numpy() #(32,3,448,448)
        # print(image_3d.shape)
        data_dict = {}
        data_dict['index'] = index
        data_dict['video_id'] = selected_video_objects['VolumeName']
        data_dict['exp_id'] = self.question_type
        text_dict = self.prepare_text(selected_video_objects)
        data_dict['text_prompt'] = text_dict['conversation']
        data_dict['labels'] = text_dict['answer']
        selected_frame_indexes = list(range(0,32))
        data_dict['frames'] = selected_frame_indexes
        data_dict['length'] = len(selected_frame_indexes)
        data_dict['images_folder'] = image_path
        pixel_values = []
        for i in selected_frame_indexes:
            frame_image = (image_3d[i,:,:,:]*255).astype(np.uint8)
            ori_width= frame_image.shape[0]
            ori_height = frame_image.shape[1]
            frame_image = Image.fromarray(frame_image)
            pixel_values.append(frame_image)
        data_dict['images'] = pixel_values
        data_dict['ori_width'] = ori_width
        data_dict['ori_height'] = ori_height
        data_dict['type'] = 'video'
        return data_dict

