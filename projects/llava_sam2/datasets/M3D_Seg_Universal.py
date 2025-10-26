import logging
import os
from typing import Literal
import pandas as pd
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
import torch.nn.functional as F
import pycocotools.mask as maskUtils
import cv2
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from monai.data import load_decathlon_datalist
from .term_dictionary import term_dict
from .utils import generate_bbox, random_click

SEG_QUESTIONS = [
    "Can you segment the {class_name} in this image?",
    "Please segment {class_name} in this image.",
    "What is {class_name} in this image? Please respond with segmentation mask.",
    "What is {class_name} in this image? Please output segmentation mask.",

    "Can you segment the {class_name} in this image",
    "Please segment {class_name} in this image",
    "What is {class_name} in this image? Please respond with segmentation mask",
    "What is {class_name} in this image? Please output segmentation mask",

    "Could you provide a segmentation mask for the {class_name} in this image?",
    "Please identify and segment the {class_name} in this image.",
    "Where is the {class_name} in this picture? Please respond with a segmentation mask.",
    "Can you highlight the {class_name} in this image with a segmentation mask?",

    "Could you provide a segmentation mask for the {class_name} in this image",
    "Please identify and segment the {class_name} in this image",
    "Where is the {class_name} in this picture? Please respond with a segmentation mask",
    "Can you highlight the {class_name} in this image with a segmentation mask",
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

class M3DSegUniversalDataset(Dataset):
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
                 sample_file,
                 mode='Training',
                 refer=False,
                 sparse_prompt='None',
                 extra_image_processor=None,
                 tokenizer=None,
                 select_number=1,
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
        self.refer = refer
        self.valid_samples = pd.read_csv(sample_file)
        self.valid_samples['dataset_id'] = self.valid_samples['dataset_id'].apply(lambda x: f"{x:04d}")
        # json_data_path = os.path.join(self.image_folder,tag, f'{tag}.json')
        # with open(json_data_path, 'r') as file:
        #     self.json_data = json.load(file)
        self.label_counts = self.valid_samples['label_name'].value_counts()
        self.label_counts = self.label_counts.reset_index()
        self.label_counts.columns = ['label_name', 'sample_count']
        # print(self.label_counts)
        self.select_number = select_number #class number
        self.sampled_frames = sampled_frames #slices number
        self.lazy = lazy
        # if self.mode == 'Training':
        #     self.videos = self.json_data['train']
        # if self.mode == 'Testing':
        #     self.videos = self.json_data['test']
        self.max_length = max_length
        self.sparse_prompt = sparse_prompt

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
                # T.Normalize(mean=self.IMAGENET_MEAN, std=self.IMAGENET_STD)
            ])
            self.preprocessor = None
        else:
            self.transformer = None
            self.preprocessor = BUILDER.build(preprocessor)

        if special_tokens is not None:
            self.tokenizer.add_tokens(special_tokens, special_tokens=True)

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

        print("M3D Universal Seg dataset, include {} items.".format(len(self.label_counts) * self.label_counts['sample_count'].max()))
        # print("M3D Universal Seg dataset, include {} items.".format(len(self.valid_samples)))

    def __len__(self):
        return len(self.label_counts) * self.label_counts['sample_count'].max() * self.repeats
        # return len(self.valid_samples) * self.repeats

    @property
    def modality_length(self):
        length_list = []
        # for i in range (len(self.label_counts) * self.label_counts['sample_count'].max()):
        for i in range(len(self)):
            cur_len = 500
            length_list.append(cur_len)
        return length_list

    def real_len(self):
        return len(self.label_counts) * self.label_counts['sample_count'].max()
        # return len(self.valid_samples)

    def prepare_text(self, n_frames, select_class_objects, num_image_tokens=16, n_fast_images=50):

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
        answers = []
        # class_data = self.json_data['labels']
        for i in select_class_objects:
            # the exp is a question
            exp = i
            # exp = i[0].lower()+i[1:]
            if not self.refer:
                question_template = random.choice(SEG_QUESTIONS)
                questions.append(question_template.format(class_name=exp))

                answers.append(random.choice(ANSWER_LIST))
            else:
                question_template = random.choice(DES_QUESTIONS)
                if exp not in term_dict.keys(): print(exp)
                questions.append(question_template.format(random.choice(term_dict[exp])))
                answer_template = random.choice(DES_ANSWERS)
                answers.append(answer_template.format(exp))
        qa_list = []
        for i, (question, answer) in enumerate(zip(questions, answers)):
            if i == 0:
                frame_tokens = frame_token_str + '\n'
                # frame_tokens = '=' + ' '
                frame_tokens = frame_tokens * n_frames
                frame_tokens = frame_tokens.strip()
                frame_tokens = fast_frame_token_str + frame_tokens
                qa_list.append(
                    {'from': 'human', 'value': frame_tokens + question + after_question_str}
                )
            else:
                qa_list.append(
                    {'from': 'human', 'value': question + after_question_str}
                )
            qa_list.append(
                {'from': 'gpt', 'value': answer}
            )

        input = ''
        conversation = []
        for msg in qa_list:
            if msg['from'] == 'human':
                input += msg['value']
            elif msg['from'] == 'gpt':
                conversation.append({'input': input, 'output': msg['value']})
                input = ''
            else:
                raise NotImplementedError

        # add system information
        conversation[0].update({'system': self._system})
        return {'conversation': conversation}

    def __getitem__(self, index):
        index = index % self.real_len()#actual index without repeat
        index_label = index % len(self.label_counts) # actual class label
        # index_label = index % len(self.valid_samples)
        index_id = index // len(self.label_counts)  #  class index
        label_name = self.label_counts['label_name'][index_label]
        label_total = self.valid_samples[self.valid_samples['label_name']==label_name].copy().reset_index(drop=True)
        index_id = index_id % len(label_total)   # actual class index
        # print('reading from the '+str(index_id)+'th of label '+str(label_name)+' label index = '+str(index_label))
        dataset_id = label_total['dataset_id'][index_id]
        sample_id = label_total['sample_id'][index_id]
        label_id = label_total['label_id'][index_id]
        # label_selected = self.valid_samples.iloc[index_label]
        # dataset_id = label_selected['dataset_id']
        # sample_id = label_selected['sample_id']
        # label_id = label_selected['label_id']
        # label_name = label_selected['label_name']
        # print('dataset_id={},sample_id={},label_id={},label_name={}'.format(dataset_id,sample_id,label_id, label_name))
        json_path = os.path.join(self.image_folder,str(dataset_id),str(dataset_id)+'.json')
        with open(json_path, 'r') as file:
            json_data = json.load(file)
        image_path = os.path.join(self.image_folder, json_data['train'][sample_id]['image'])
        # print(f'reading from path {image_path} with label id={label_id} dataset id = {dataset_id} sample id={sample_id}')
        mask_path = os.path.join(self.image_folder, json_data['train'][sample_id]['label'])
        # selected_video_objects = self.videos[index] # dict of image and mask ids for current video
        # class_objects = copy.deepcopy(self.json_data['labels'])
        # class_objects.pop('0',None)
        # assert len(class_objects.keys()) == self.json_data['label'] -1
        # if len(class_objects.keys()) >= self.select_number:
        #     select_class_index = np.random.choice(list(class_objects.keys()), self.select_number, replace=False)
        # else:
        #     select_class_index = np.random.choice(list(class_objects.keys()), self.select_number, replace=True)
        # image_path = os.path.join(self.image_folder,selected_video_objects['image'])
        # mask_path = os.path.join(self.image_folder,selected_video_objects['label'])
        image_3d = np.load(image_path)
        image_min = image_3d.min()
        image_max = image_3d.max()
        image_3d = (image_3d - image_min) / (image_max - image_min)
        allmatrix_sp = sparse.load_npz(mask_path)
        gt_shape = ast.literal_eval(mask_path.split('.')[-2].split('_')[-1])
        mask_3d = allmatrix_sp.toarray().reshape(gt_shape).astype(np.uint8)
        video_length = image_3d.shape[3]
        select_class_index = np.array([json_data['labels'][str(label_id+1)]])
        data_dict = {}
        text_dict = self.prepare_text(self.sampled_frames, [label_name])
        data_dict['conversation'] = text_dict['conversation']
        # print(text_dict['conversation'])
        mask = []

        for i in range(mask_3d.shape[-1]):
            if np.sum(mask_3d[label_id,:,:, i]) > 0:
                break
        starting_frame_nonzero = i
        for j in reversed(range(mask_3d.shape[-1])):
            if np.sum(mask_3d[label_id,:,:, j]) > 0:
                break
        ending_frame_nonzero = j+1
        if ending_frame_nonzero < starting_frame_nonzero:
            print(image_path, label_name, label_id, dataset_id, sample_id)
        # if starting_frame_nonzero< ending_frame_nonzero:
        #     selected_frame_indexes = list(range(starting_frame_nonzero,ending_frame_nonzero))
        # if  starting_frame_nonzero ==  ending_frame_nonzero:
        #     selected_frame_indexes=[starting_frame_nonzero]
        # if starting_frame_nonzero > ending_frame_nonzero:
        #     selected_frame_indexes = list(range(video_length))
        if (starting_frame_nonzero > ending_frame_nonzero -32) & (starting_frame_nonzero+32 <= video_length ):
            selected_frame_indexes = list(range(starting_frame_nonzero, starting_frame_nonzero+32))
        if (starting_frame_nonzero > ending_frame_nonzero -32) & (starting_frame_nonzero+32 > video_length ):
            selected_frame_indexes = list(range(video_length-32, video_length))
        if starting_frame_nonzero <= ending_frame_nonzero -32:
            selected_frame_indexes = list(range(starting_frame_nonzero, ending_frame_nonzero))
        if len(selected_frame_indexes) >60:
            i = np.random.randint(0,len(selected_frame_indexes)-50)
            selected_frame_indexes = selected_frame_indexes[i:50+i]
        # if video_length > self.sampled_frames + 1:
        #     selected_start_frame = np.random.choice(video_length - self.sampled_frames, 1, replace=False)
        #     selected_frame_indexes = [selected_start_frame[0] + _i for _i in range(self.sampled_frames)]
        # else:
        #     selected_frame_indexes = np.random.choice(video_length, self.sampled_frames, replace=True)
        # selected_frame_indexes.sort()
        if mask_3d.shape[3] <10:
            print(("flag1",image_path, label_name, label_id, dataset_id, sample_id))
        for j in selected_frame_indexes:
            mask.append(copy.deepcopy(mask_3d[label_id,:,:,j]))
        data_dict['images'] = image_path
        # assert 'images' in data_dict.keys()
        # print("mask shape:",mask_3d.shape)
        # print(f"mask length ={len(mask)},sample={selected_frame_indexes[0]},stop={selected_frame_indexes[-1]}, start={starting_frame_nonzero}, end={ending_frame_nonzero}")
        pixel_values = []
        extra_pixel_values = []
        num_video_tokens = None
        num_frame_tokens = None
        if data_dict.get('images', None) is not None:
            # frames_files = data_dict['images']
            # frames_files = [os.path.join(self.image_folder, frame_file) for frame_file in frames_files]
            for i in selected_frame_indexes:
                frame_image = (image_3d[0,:,:,i]*255).astype(np.uint8)
                ori_width= frame_image.shape[0]
                ori_height = frame_image.shape[1]
                frame_image = Image.fromarray(np.stack([frame_image,frame_image,frame_image], axis=-1))
                if self.extra_image_processor is not None:
                    g_image = np.array(frame_image) # for grounding
                    g_image = self.extra_image_processor.apply_image(g_image)
                    g_pixel_values = torch.from_numpy(g_image).permute(2, 0, 1).contiguous()
                    extra_pixel_values.append(g_pixel_values)

                if self.preprocessor is not None:
                    pass
                else:
                    # print("test_flga0000: processed by self.transformer")
                    frame_image = self.transformer(frame_image)
                pixel_values.append(frame_image)
            #print(pixel_values[0].shape)
            if self.preprocessor is not None:
                if self.arch_type == 'qwen':
                    _data_dict = self.preprocessor(pixel_values, do_resize=True, size=(self.image_size, self.image_size))
                    _data_dict['pixel_values'] = torch.tensor(_data_dict['pixel_values'], dtype=torch.float)
                    _data_dict['image_grid_thw'] = torch.tensor(_data_dict['image_grid_thw'], dtype=torch.int)
                    num_frame_tokens = int(_data_dict['image_grid_thw'][0].prod() * (self.downsample_ratio ** 2))
                    num_frames = _data_dict['image_grid_thw'].shape[0]
                    num_video_tokens = num_frame_tokens * num_frames
                elif self.arch_type == 'llava':
                    _data_dict = self.preprocessor(pixel_values, do_resize=True, size=(self.image_size, self.image_size))
                    _data_dict['pixel_values'] = np.stack(_data_dict['pixel_values'], axis=0)
                    _data_dict['pixel_values'] = torch.tensor(_data_dict['pixel_values'], dtype=torch.float)
                else:
                    raise NotImplementedError
                data_dict.update(_data_dict)
            else:
                pixel_values = torch.stack(pixel_values, dim=0) # (n_f, 3, h, w)
                data_dict['pixel_values'] = pixel_values
            if self.extra_image_processor is not None:
                data_dict['g_pixel_values'] = extra_pixel_values
            # process and get masks
            masks = torch.from_numpy(np.stack(mask))
            data_dict['masks'] = masks
            if self.sparse_prompt == 'point':
                points = []
                for i in range(3):
                    frame_idx = np.random.randint(0, len(masks))
                    selected_mask = masks[frame_idx]
                    label, clicks = random_click(selected_mask)
                    points.append({'frame_idx':frame_idx,'coordinates':clicks,'clcik_label':label})

                data_dict['points'] = points
            if self.sparse_prompt == 'bbox':
                frame_idx = np.random.randint(0, len(masks))
                selected_mask = masks[frame_idx]
                box = generate_bbox(selected_mask)
                data_dict['bboxes'] = {'frame_idx':frame_idx,'box_coordinates':box}



        else:
            data_dict['pixel_values'] = torch.zeros(0, 3, self.image_size, self.image_size)
            data_dict['masks'] = None

        if num_video_tokens is not None:
            assert self.patch_token == 1
            input_str = data_dict['conversation'][0]['input']
            input_str = input_str.replace(self.IMG_CONTEXT_TOKEN, self.IMG_CONTEXT_TOKEN * num_frame_tokens)
            assert input_str.count(self.IMG_CONTEXT_TOKEN) == num_video_tokens
            data_dict['conversation'][0]['input'] = input_str

        result = self.template_map_fn(data_dict)
        data_dict.update(result)
        result = video_lisa_encode_fn(data_dict, tokenizer=self.tokenizer, max_length=self.max_length)
        data_dict.update(result)
        img_temp = data_dict['pixel_values'].unsqueeze(0).permute(0,2,1,3,4)
        # print("test_flag1111:",img_temp.shape)
        img_temp = F.interpolate(img_temp, size=(32,448,448), mode='trilinear', align_corners=False)
        data_dict['pixel_values'] = img_temp.permute(0,2,1,3,4).squeeze(0)
        data_dict['type'] = 'video'
        return data_dict

    def visualization_debug(self, data_dict):
        save_folder = os.path.join(self.save_folder, 'sample_{}'.format(self.cur_number))
        if not os.path.exists(save_folder):
            os.mkdir(save_folder)
        self.cur_number += 1

        # images

        show_images = []

        pixel_values = data_dict['pixel_values']
        save_folder_image = os.path.join(save_folder, 'image')
        if not os.path.exists(save_folder_image):
            os.mkdir(save_folder_image)
        for i_image, image_pixel_value in enumerate(pixel_values):
            # print(image_pixel_value.shape)
            image_pixel_value[0] = image_pixel_value[0] * 0.2686
            image_pixel_value[1] = image_pixel_value[1] * 0.2613
            image_pixel_value[2] = image_pixel_value[2] * 0.2757
            image_pixel_value[0] = image_pixel_value[0] + 0.4814
            image_pixel_value[1] = image_pixel_value[1] + 0.4578
            image_pixel_value[2] = image_pixel_value[2] + 0.4082
            image_pixel_value = image_pixel_value * 255
            image_pixel_value = image_pixel_value.permute(1, 2, 0)
            image_pixel_value = image_pixel_value.to(torch.uint8).numpy()
            # print(os.path.join(save_folder_image, '{}.jpg'.format(i_image)))
            # print(image_pixel_value.shape)
            show_images.append(image_pixel_value)
            cv2.imwrite(os.path.join(save_folder_image, '{}.jpg'.format(i_image)), image_pixel_value)

        # text
        input_text = self.tokenizer.decode(data_dict['input_ids'], skip_special_tokens=False)
        with open(os.path.join(save_folder, 'text.json'), 'w') as f:
            json.dump([input_text], f)

        # masks
        save_folder_mask = os.path.join(save_folder, 'mask')
        if not os.path.exists(save_folder_mask):
            os.mkdir(save_folder_mask)
        n_frames = len(pixel_values)
        masks = data_dict['masks']
        _, h, w = masks.shape
        masks = masks.reshape(-1, n_frames, h, w)
        for i_obj, obj_masks in enumerate(masks):
            save_folder_mask_obj_folder = os.path.join(save_folder_mask, 'obj_{}'.format(i_obj))
            if not os.path.exists(save_folder_mask_obj_folder):
                os.mkdir(save_folder_mask_obj_folder)
            for i_frame, f_mask in enumerate(obj_masks):
                f_mask = f_mask.numpy()
                f_mask = f_mask * 255
                f_mask = np.stack([f_mask * 1, f_mask * 0, f_mask * 0], axis=2)
                f_mask = show_images[i_frame] * 0.3 + 0.7 * f_mask
                f_mask = f_mask.astype(np.uint8)
                cv2.imwrite(os.path.join(save_folder_mask_obj_folder, '{}.png'.format(i_frame)), f_mask)
        return
