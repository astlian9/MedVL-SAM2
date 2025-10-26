import torch
import numpy as np
from projects.llava_sam2.models.preprocess.image_resize import DirectResize
from projects.llava_sam2.datasets import VideoReVOSDataset, VideoMeVISDataset, VideoRefYoutubeVOSDataset, \
    video_lisa_collate_fn, VideoSAM2Dataset
from xtuner.utils import PROMPT_TEMPLATE
from xtuner.dataset.map_fns import template_map_fn_factory
from transformers import AutoTokenizer
from projects.llava_sam2.datasets import M3DRefSegDataset, M3DSegDataset, M3DSegUniversalDataset,\
    M3DCapDataset, M3DVQADataset, CTRATECapDataset, CTRATECapDataset_new
from torch.utils.data import DataLoader
from projects.llava_sam2.evaluation.dataset.m3d_seg_eval import M3DSegDataset_eval
from projects.llava_sam2.evaluation.dataset.m3d_vqa_close_end import M3DVQADataset_closed_eval
from projects.llava_sam2.evaluation.dataset.m3d_cap_eval import M3DCAPDataset_eval
from projects.llava_sam2.evaluation.dataset.ctrate_cap_eval import CTRATECAPDataset_eval
from projects.llava_sam2.evaluation.dataset.ctrate_cap_eval_new import CTRATECAPDataset_eval_new
from projects.llava_sam2.evaluation.dataset.m3d_ref_seg_eval import M3DRefSegDataset_eval
special_tokens = ['[SEG]', '<p>', '</p>', '<vp>', '</vp>']
prompt_template = PROMPT_TEMPLATE.phi3_chat
template_map_fn = dict(type = template_map_fn_factory, template = prompt_template)
extra_image_processor = dict(type=DirectResize,target_length=1024)
tokenizer = dict(
    type=AutoTokenizer.from_pretrained,
    pretrained_model_name_or_path='pretrained/InternVL2_5-4B/',
    trust_remote_code=True,
    padding_side='right')
# dataset = M3DRefSegDataset(image_folder='data/M3D_RefSeg/M3D-RefSeg/',
#                            expression_file='data/M3D_RefSeg/M3D_RefSeg_train.csv', tokenizer=tokenizer,
#                            max_length=8192, lazy=True, repeats=4, special_tokens=special_tokens,
#                            sampled_frames=32, extra_image_processor=extra_image_processor, template_map_fn=template_map_fn)
# dataset = M3DSegDataset(image_folder='data/M3D_Seg/M3D-Seg',
#                            tag='0005',mode='Training', tokenizer=tokenizer,
#                            max_length=8192, lazy=True, repeats=4, special_tokens=special_tokens,
#                            sampled_frames=32, extra_image_processor=extra_image_processor, template_map_fn=template_map_fn)
dataset = M3DSegUniversalDataset(image_folder='data/M3D_Seg/M3D-Seg',sample_file='data/M3D_Seg/valid_samples_labeled_cleaned.csv',mode='Training',
                                 refer=False, sparse_prompt='None', tokenizer=tokenizer,
                           max_length=8192, lazy=True, repeats=1, special_tokens=special_tokens,
                           sampled_frames=32, extra_image_processor=extra_image_processor, template_map_fn=template_map_fn)
# dataset = M3DCapDataset(image_folder='/blue/kgong/wujiong/Experiments/VLM/M3D/Data/data/',cap_file='/blue/kgong/wujiong/Experiments/VLM/M3D/Data/data/M3D_Cap_npy/M3D_Cap.json',mode='Testing', tokenizer=tokenizer,
#                            max_length=8192, lazy=True, repeats=1, special_tokens=special_tokens,
#                            sampled_frames=32, extra_image_processor=extra_image_processor, template_map_fn=template_map_fn)
# dataset = CTRATECapDataset_new(image_folder='/orange/kgong/yxing2/CT_RATE/data_volumes/dataset/train_fixed',
#                         cap_file='/orange/kgong/yxing2/CT_RATE/data_volumes/vqa/train_vqa_filtered.json',
#                         mode='Training', tokenizer=tokenizer, max_length=8192, lazy=True, repeats=1,
#                         special_tokens=special_tokens, sampled_frames=32,
#                         extra_image_processor=extra_image_processor, template_map_fn=template_map_fn)
# dataset = M3DVQADataset(image_folder='/blue/kgong/wujiong/Experiments/VLM/M3D/Data/data/',vqa_file='/blue/kgong/yxing2/Sa2VA-main/data/M3D_VQA/M3D_VQA_train.csv',mode='Training', tokenizer=tokenizer,
#                            max_length=8192, lazy=True, repeats=1, special_tokens=special_tokens,
#                            sampled_frames=32, extra_image_processor=extra_image_processor, template_map_fn=template_map_fn)
# dataset = M3DSegDataset_eval(image_folder='data/M3D_Seg/M3D-Seg',
#                            tag='0012',mode='Testing', refer=False)
# dataset = M3DVQADataset_closed_eval(image_folder='/blue/kgong/wujiong/Experiments/VLM/M3D/Data/data/',
#                                     vqa_file='/blue/kgong/yxing2/Sa2VA-main/data/M3D_VQA/M3D_VQA_test1k.csv')
# dataset = M3DCAPDataset_eval(image_folder='/blue/kgong/wujiong/Experiments/VLM/M3D/Data/data/',
#                                     vqa_file='/blue/kgong/wujiong/Experiments/VLM/M3D/Data/data/M3D_Cap_npy/M3D_Cap.json',
#                              mode='Testing100')
# dataset = CTRATECAPDataset_eval(image_folder='/orange/kgong/yxing2/CT_RATE/data_volumes/dataset/train_fixed',
#                         vqa_file='/orange/kgong/yxing2/CT_RATE/data_volumes/radiology_text_reports/train_reports.csv',
#                         question_type='Findings')
# dataset = CTRATECAPDataset_eval_new(image_folder='/orange/kgong/yxing2/CT_RATE/data_volumes/dataset/valid_fixed',
#                         vqa_file='/blue/kgong/yxing2/CT_CHAT/validation_work_dir/validation_report.json',
#                         question_type='Findings')
# dataset = VideoRefYoutubeVOSDataset(image_folder='data/video_datas/rvos/train/JPEGImages/',
#                                     expression_file='data/video_datas/rvos/meta_expressions/train/meta_expressions.json',
#                                     mask_file='data/video_datas/rvos/mask_dict.pkl',
#                                     tokenizer=tokenizer, max_length=8192, lazy=True, repeats=4, special_tokens=special_tokens,
#                                     sampled_frames=5, extra_image_processor=extra_image_processor, template_map_fn=template_map_fn)
# dataset = M3DRefSegDataset_eval(image_folder='data/M3D_RefSeg/M3D-RefSeg/',
#                            expression_file='data/M3D_RefSeg/M3D_RefSeg_test.csv')
dataloader_m3d = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0, collate_fn=video_lisa_collate_fn)
# dataloader_m3d = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=lambda x:x[0])
tokenizer_test = AutoTokenizer.from_pretrained('work_dirs/sa2va_4b_mixer_ctrate_m3d_e5_new',trust_remote_code=True,
    padding_side='right')

def M3D_batch(dataloader):
    # for batch_idx, batch in enumerate(dataloader):
    #     if batch['data']['pixel_values'].shape == [4,32,3,448,448]:
    #         print(batch['data']['pixel_values'].shape)
    # batch = next(iter(dataloader))
    data_iterator = iter(dataloader)
    for i in range(1):
    # labels = torch.clamp(batch['data']['labels'][0], min=0)
    # print(batch['data']['input_ids'][0])
    # for i in range(len(batch['data']['input_ids'])):
    #     print(tokenizer_test.decode(batch['data']['input_ids'][i]))
        print(f"this is patch {i}")
        batch = next(data_iterator)
        print(batch['data']['masks'][0].shape,batch['data']['pixel_values'].min(),batch['data']['pixel_values'].max(),len(batch['data']['g_pixel_values']))
        if 'bboxes' in batch['data'].keys():
            print(batch['data']['bboxes'])
        if 'points' in batch['data'].keys():
            print(batch['data']['points'])
    # print(batch['data']['g_pixel_values'][0].max(), batch['data']['g_pixel_values'][0].min(),batch['data']['g_pixel_values'][0].shape, len(batch['data']['g_pixel_values']))
        for key, value in batch['data'].items():
            print(key, type(value))
    #
    # print(batch['video_id'],batch['text_prompt'],len((batch['images'])),np.array(batch['images'][0]).max(),
    #       np.array(batch['images'][0]).min(), np.array(batch['images'][0]).shape,type(batch['images'][0]),
    #       type(batch['exp_id']))#,batch['masks'].shape, np.unique(batch['masks']))
    return batch

if __name__ == '__main__':
    M3D_batch(dataloader_m3d)
