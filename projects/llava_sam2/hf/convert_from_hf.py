import argparse
import copy
import os.path as osp
import torch
from mmengine.dist import (collect_results, get_dist_info, get_rank, init_dist,
                           master_only)
from xtuner.registry import BUILDER
from xtuner.configs import cfgs_name_path
from xtuner.model.utils import guess_load_checkpoint
from mmengine.config import Config
from mmengine.fileio import PetrelBackend, get_file_backend
from mmengine.config import ConfigDict
import os
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel

def convert_dict2config_dict(input):
    input = ConfigDict(**input)
    for key in input.keys():
        if isinstance(input[key], dict):
            input[key] = convert_dict2config_dict(input[key])
    return input

TORCH_DTYPE_MAP = dict(
    fp16=torch.float16, bf16=torch.bfloat16, fp32=torch.float32, auto='auto')

def parse_args():
    parser = argparse.ArgumentParser(description='toHF script')
    parser.add_argument('config', help='config file name or path.')
    parser.add_argument('--hf-model', help='pth of hf_model folder')
    parser.add_argument(
        '--save-path', type=str, default='./work_dirs/hf_model', help='save pth file folder name')
    args = parser.parse_args()
    return args

@master_only
def master_print(msg):
    print(msg)

def main():
    args = parse_args()

    # build model
    if not osp.isfile(args.config):
        try:
            args.config = cfgs_name_path[args.config]
        except KeyError:
            raise FileNotFoundError(f'Cannot find {args.config}')

    # load config
    cfg = Config.fromfile(args.config)
    model = BUILDER.build(cfg.model)

    model._merge_lora()
    model.mllm.transfer_to_hf = True

    all_state_dict = model.all_state_dict()

    #load hf_model
    # model_hf = AutoModelForCausalLM.from_pretrained(args.hf_model, torch_dtype='auto',
                                                    # device_map='auto', trust_remote_code=True)
    model_hf = AutoModelForCausalLM.from_pretrained(args.hf_model, torch_dtype='auto', trust_remote_code=True)
    all_state_dict_new = model_hf.state_dict()


    name_map = {'mllm.model.': '', '.gamma': '.g_weight','mllm.medical_encoder':'medical_encoder','mllm.medical_proj':'medical_proj'}
    for key in all_state_dict.keys():
        new_key = copy.deepcopy(key)
        for _text in name_map.keys():
            new_key = new_key.replace(_text, name_map[_text])
        all_state_dict[key] = all_state_dict_new[new_key]

    model.load_state_dict(all_state_dict, strict=False)
    # model.save_pretrained(args.save_path)
    torch.save(model.all_state_dict(), args.save_path)
    print(f"Save the hf weights into {args.save_path}")

if __name__ == '__main__':
    main()