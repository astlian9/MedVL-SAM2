# MedVL-SAM2: A unified 3D medical vision-language model for multimodal reasoning and prompt-driven  segmentation

[\[🏠 MedVL-SAM2\]](https://github.com/astlian9/MedVL-SAM2)  [\[📜 arXiv\]](https://arxiv.org/abs/2601.09879)



## Opensource progress

- [x] Release Demo.
- [✅] Release evaluation code for each dataset. 
- [x] Release model weight.
- [✅] Release training code for InterVL-4b model.
- [x] Release inference and test code.


## Overview

This repository contains the code for the paper "MedVL-SAM2: A unified 3D medical vision-language model for multimodal reasoning and prompt-driven segmentation".



## Model Zoo

Model Weight will be released soon.


## Demos

We provide a script that implements interactive chat using gradio, which requires installing `gradio`. You can try it to build a local chat interface quickly.
Relace PATH/TO/Model to the actual model weight
```shell
PYTHONPATH=. python projects/llava_sam2/gradio/app.py PATH/TO/Model
```



## Environment

Use `uv` to manage dependencies. Run `uv sync` to install everything, choosing the extra based on your model family:
- `uv sync --extra=legacy` for InternVL2.5 or earlier models (legacy Transformers).
- `uv sync --extra=latest` for newer models (latest Transformers).


## Training
To run the training, you can run the following command. You can adjust the batch size in the config file. Replace 8 with your GPU numbers
At least 80 GB GPU memories are required to run the training.
```shell
bash tools/dist.sh train projects/llava_sam2/sa2va_4b_vlm_mixer_combined.py 8
```

## Evaluation
### Evaluation on Segmentation tasks
The following commands were provided to evaluate the model on multi tasks. At least 20 GB GPU memories are required to runt the evaluation.
Evaluation on Segmentation Task:
Replace 8 with your GPU numbers, Replace CTOrg to other datasets you want to test, Replace point to other prompt or just disable it. Add --refer to enable referring segmentation.
```shell
bash projects/llava_sam2/evaluation/dist_test.sh\
 M3d_eval.py\
  work_dirs/sa2va_4b_mixer_interactive_seg/ 8\
   --dataset CTOrg --prompt point --work_dir work_dirs/foobar_ctorg/
```

### Evaluation on Report generation tasks
Replace 8 with your GPU numbers. Replace work_dirs/foobar_ctrate_cap with your path to save results
```shell
bash projects/llava_sam2/evaluation/dist_test.sh \
  M3d_eval_cap_ctrate.py \
  work_dirs/sa2va_4b_mixer_interactive_seg/ \
  1 \
  --work_dir work_dirs/foobar_ctrate_cap
```

### Evaluation on VQA tasks
Replace 8 with your GPU numbers. Replace work_dirs/foobar_ctrate_vqa with your path to save results
```shell
bash projects/llava_sam2/evaluation/dist_test.sh \
  M3d_eval_vqa_ctrate.py \
  work_dirs/sa2va_4b_mixer_interactive_seg/ \
  1 \
  --work_dir work_dirs/foobar_ctrate_vqa
```







## References
If you find this repository useful, please consider referring to the following paper:
```
@article{medvlsam2unified3dmedical,
  title={MedVL-SAM2: A unified 3D medical vision-language model for multimodal reasoning and prompt-driven segmentation},
  author={Yang Xing and Jiong Wu and Savas Ozdemir and Ying Zhang and Yang Yang and Wei Shao and Kuang Gong},
  journal={arXiv pre-print},
  year={2026}
}
```