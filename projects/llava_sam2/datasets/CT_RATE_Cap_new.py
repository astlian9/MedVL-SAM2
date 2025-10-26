import logging
import os
from typing import Literal
import pandas as pd
import nibabel as nib
import torch
from datasets import Dataset as HFDataset
from datasets import DatasetDict
from mmengine import print_log
from PIL import Image
from torch.utils.data import Dataset
import numpy as np
from scipy import sparse
from xtuner.registry import BUILDER
from xtuner.dataset.huggingface import build_origin_dataset
import copy
import ast
import json
from .encode_fn import video_lisa_encode_fn
import json
import random
import pycocotools.mask as maskUtils
import cv2
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from monai.data import load_decathlon_datalist
import torch.nn.functional as F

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

class CTRATECapDataset_new(Dataset):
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
                 cap_file,
                 mode='Training',
                 extra_image_processor=None,
                 tokenizer=None,
                 select_number=5,
                 sampled_frames=32,
                 offline_processed_text_folder=None,
                 template_map_fn=None,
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
        self.tokenizer = BUILDER.build(tokenizer)
        self.image_folder = image_folder
        self.mode = mode
        json_data_path = cap_file
        with open(json_data_path, 'r') as file:
            self.videos = json.load(file)
        # self.videos = pd.read_csv(cap_file)
        # self.videos['Impressions_EN'] = self.videos['Impressions_EN'].fillna('Not given.')
        # self.videos['Findings_EN'] = self.videos['Findings_EN'].fillna('Not given.')
        self.select_number = select_number #class number
        self.sampled_frames = sampled_frames #slices number
        self.lazy = lazy
        # if self.mode == 'Training':
        #     self.videos = self.json_data['train']
        # if self.mode == 'Testing':
        #     self.videos = self.json_data['test1k']
        self.max_length = max_length

        self.template_map_fn = template_map_fn
        if isinstance(self.template_map_fn, dict) and self.lazy:
            _type = self.template_map_fn['type']
            del self.template_map_fn['type']
            self.template_map_fn = _type(**self.template_map_fn)

        if offline_processed_text_folder :
            print_log(
                'Both `offline_processed_text_folder` and '
                '`data_path` are set, and we load dataset from'
                '`offline_processed_text_folder` '
                f'({offline_processed_text_folder})',
                logger='current',
                level=logging.WARNING)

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

        if special_tokens is not None:
            self.tokenizer.add_tokens(special_tokens, special_tokens=True)
        # self.tokenizer.add_tokens(['<impression_start>','<impression_end>',
        #                            '<finding_start>','<finding_end>'],special_tokens=True)
        self.use_fast = use_fast
        self.n_fast_images = n_fast_images
        self.fast_pool_size = fast_pool_size

        self.frame_contiguous_sample = frame_contiguous_sample
        # print(self.tokenizer.convert_tokens_to_ids('<finding_start>'))
        # for visualization debug
        self.save_folder = './work_dirs/video_debug/'
        self.cur_number = 0

        # exist_thr
        self.exist_thr = 8
        self.fast_token_after_question = fast_token_after_question
        if self.fast_token_after_question:
            assert self.use_fast

        print("CT_RATE_new Caption dataset, include {} items.".format(len(self.videos)))

    def __len__(self):
        return len(self.videos) * self.repeats

    @property
    def modality_length(self):
        length_list = []
        for i in range(len(self.videos)):
            cur_len = 500
            length_list.append(cur_len)
        return length_list

    def real_len(self):
        return len(self.videos)

    def prepare_text(self, n_frames, selected_sample, num_image_tokens=16, n_fast_images=50):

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

        # questions = [random.choice(REPORT_QUESTIONS)]
        # answers = [f"<impression_start> Impression: {selected_sample['Impressions_EN']} <impression_end>"
        #            f"<finding_start> Findings: {selected_sample['Findings_EN']} <finding_end>"]
        # if (selected_sample['Impressions_EN'] != 'Not given.'):
        #     questions.append(random.choice(IMPRESSIONS_QUESTIONS))
        #     answers.append(selected_sample['Impressions_EN'])
        # if selected_sample['Findings_EN'] != 'Not given.':
        #     questions.append(random.choice(FINDINGS_QUESTIONS))
        #     answers.append(selected_sample['Findings_EN'])
        msg_list = selected_sample['conversations'].copy()
        msg_initial = msg_list[0]['value'].split('<')[1][7:]
        frame_tokens = frame_token_str + '\n'
        # frame_tokens = '=' + ' '
        frame_tokens = frame_tokens * n_frames
        frame_tokens = frame_tokens.strip()
        frame_tokens = fast_frame_token_str + frame_tokens
        msg_list[0]['value'] = frame_tokens+msg_initial
        input = ''
        conversation = []
        for msg in msg_list:
            if msg['from'] == 'human':
                input += msg['value']
                input = input.replace("<multiple_choice>", "")
                input = input.replace("<long_answer>", "")
                input = input.replace("<short_answer>", "")
                input = input.replace("<report_generation>", "")
            elif msg['from'] == 'gpt':
                conversation.append({'input': input, 'output': msg['value']})
                input = ''
            else:
                raise NotImplementedError

        # add system information
        conversation[0].update({'system': self._system})
        # print('conversation is', conversation)
        return {'conversation': conversation}

    def __getitem__(self, index):
        # print(index)
        index = index % self.real_len()
        selected_video_objects = self.videos[index] # dict of image and mask ids for current video
        if 'image' not in selected_video_objects.keys():
            print(selected_video_objects)

        image_name = selected_video_objects['image']
        image_ids = image_name.split('_')
        image_majorfolder = image_ids[0]+'_'+image_ids[1]
        image_subfolder = image_ids[0]+'_'+image_ids[1]+'_'+image_ids[2]
        # image_path = os.path.join(self.image_folder,image_majorfolder, image_subfolder,image_name)
        image_path=os.path.join('/orange/kgong/yxing2/CT_RATE/data_volumes/dataset/preprocessed/train',image_name.replace(".nii.gz",'.npy'))
        # text_path = os.path.join(self.image_folder, selected_video_objects['text'])
        # with open(text_path, 'r') as text_file:
        #     raw_text = text_file.read()
        # mask_path = os.path.join(self.image_folder,selected_video_objects['label'])
        # raw_image = nib.load(image_path)
        # image_3d = raw_image.get_fdata()
        # image_min = image_3d.min()
        # image_max = image_3d.max()
        # image_3d = (image_3d - image_min) / (image_max - image_min)

        data_dict = {}
        text_dict = self.prepare_text(self.sampled_frames, selected_video_objects)
        data_dict['conversation'] = text_dict['conversation']
        data_dict['images'] = image_path
        # print(image_path)
        # assert 'images' in data_dict.keys()
        pixel_values = []
        extra_pixel_values = []
        num_video_tokens = None
        num_frame_tokens = None
        if data_dict.get('images', None) is not None:
            # img_temp = torch.from_numpy(np.stack([image_3d,image_3d,image_3d],axis=0))
            # img_temp = img_temp.permute(0,3,1,2).unsqueeze(0)
            # print(img_temp.shape)
            # img_temp = F.interpolate(img_temp, size=(32, 448, 448), mode='trilinear', align_corners=False)
            # data_dict['pixel_values'] = img_temp.permute(0, 2, 1, 3, 4).squeeze(0)
            data_dict['pixel_values'] = torch.from_numpy(np.load(image_path))

        if num_video_tokens is not None:
            assert self.patch_token == 1
            input_str = data_dict['conversation'][0]['input']
            input_str = input_str.replace(self.IMG_CONTEXT_TOKEN, self.IMG_CONTEXT_TOKEN * num_frame_tokens)
            assert input_str.count(self.IMG_CONTEXT_TOKEN) == num_video_tokens
            data_dict['conversation'][0]['input'] = input_str
        try:
            result = self.template_map_fn(data_dict)
        except Exception as e:
            for i, j in data_dict.items():
                print(i, j)
        data_dict.update(result)
        result = video_lisa_encode_fn(data_dict, tokenizer=self.tokenizer, max_length=self.max_length)
        data_dict.update(result)

        data_dict['type'] = 'video'
        return data_dict
