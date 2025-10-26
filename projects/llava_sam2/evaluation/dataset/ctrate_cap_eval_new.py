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


REPORT_QUESTIONS=["Can you generate the report for the following chest CT image?",
                  "Please provide the radiology report for the chest CT image mentioned.",
                  "I need the radiology report for the given chest CT image.",
                  "Could you create a report for this chest CT scan?",
                  "Would you mind generating the radiology report for the specified chest CT image?",
                  "Please generate the report for the chest CT image provided.",
                  "Can you produce the radiology report for the attached chest CT image?",
                  "I need a detailed report for the given chest CT image.",
                  "Could you write the radiology report for this chest CT scan?",
                  "Please give the radiology report for the specified chest CT image.",
                  "Generate radiology report for the CT.",
                  "Produce the report for this CT image.",
                  "Write a radiology report for the following CT scan.",
                  "Create a report for this chest CT.",
                  "Provide the radiology report for this CT image.",
                  "Can you generate the report for the following chest CT volume?",
                  "Please provide the radiology report for the chest CT volume mentioned.",
                  "I need the radiology report for the given chest CT volume.",
                  "Could you create a report for this chest CT volume?",
                  "Would you mind generating the radiology report for the specified chest CT volume?",
                  "Please generate the report for the chest CT volume provided.",
                  "Can you produce the radiology report for the attached chest CT volume?",
                  "I need a detailed report for the given chest CT volume.",
                  "Could you write the radiology report for this chest CT volume?",
                  "Please give the radiology report for the specified chest CT volume.",
                  "Generate radiology report for the CT volume.",
                  "Produce the report for this CT volume.",
                  "Write a radiology report for the following CT volume.",
                  "Create a report for this chest CT volume.",
                  "Provide the radiology report for this CT volume.",
                  "Can you generate the report for the following chest CT scan?",
                  "Please provide the radiology report for the chest CT scan mentioned.",
                  "I need the radiology report for the given chest CT scan.",
                  "Could you create a report for this chest CT scan?",
                  "Would you mind generating the radiology report for the specified chest CT scan?",
                  "Please generate the report for the chest CT scan provided.",
                  "Can you produce the radiology report for the attached chest CT scan?",
                  "I need a detailed report for the given chest CT scan.",
                  "Could you write the radiology report for this chest CT scan?",
                  "Please give the radiology report for the specified chest CT scan.",
                  "Generate radiology report for the CT scan.",
                  "Produce the report for this CT scan.",
                  "Write a radiology report for the following CT scan.",
                  "Create a report for this chest CT scan.",
                  "Provide the radiology report for this CT scan."]

ANSWER_LIST = [
    "It is [SEG].",
    "Sure, [SEG].",
    "Sure, it is [SEG].",
    "Sure, the segmentation result is [SEG].",
    "[SEG].",
]

class CTRATECAPDataset_eval_new(Dataset):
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
        json_data_path = vqa_file
        with open(json_data_path, 'r') as file:
            self.videos = json.load(file)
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
                # T.Normalize(mean=self.IMAGENET_MEAN, std=self.IMAGENET_STD)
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

        print("CTRATE Report Generation Test dataset, include {} items.".format(len(self.videos)))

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
        conversation = selected_sample['conversations']
        question = conversation[0]['value'][:-19]
        # question = '<image>' + '\n'+question #+ ' ' + choices
        answer = conversation[1]['value']
        # answer = f"<impression_start> Impression: {selected_sample['Impressions_EN']} <impression_end> " \
        #          f"<finding_start> Findings: {selected_sample['Findings_EN']} <finding_end>"

        return {'conversation': question,'answer': answer}

    def __getitem__(self, index):
        selected_video_objects = self.videos[index]# dict of image and mask ids for current video
        image_name = selected_video_objects['image']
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
        image_3d = img_temp.permute(0, 2, 3, 4, 1).squeeze(0).numpy() #(32,448,448,3)
        # print(image_3d.shape)
        data_dict = {}
        data_dict['index'] = index
        data_dict['video_id'] = selected_video_objects['id']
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

