# MedVL-SAM2: A unified 3D medical vision-language model for multimodal reasoning and prompt-driven  segmentation

[\[🏠 Sa2VA\]](https://github.com/astlian9/MedVL-SAM2)  [\[📜 arXiv\]](https://arxiv.org/abs/2601.09879) [\[🤗 HuggingFace\]](https://huggingface.co/collections/ByteDance/sa2va-model-zoo-677e3084d71b5f108d00e093) [\[Gradio Demo (Ours internal: Sa2VA-4B)\]](https://5512470799b6b35fbc.gradio.live/) [\[Gradio Demo (By HuggingFace Offical)\]](https://huggingface.co/spaces/fffiloni/Sa2VA-simple-demo) 



## Opensource progress

- [x] Release Demo.
- [x] Release evaluation code for each dataset. 
- [x] Release model weight.
- [x] Release training code for InterVL-4b model.
- [x] Release inference and test code.


## Overview

This repository contains the code for the paper "MedVL-SAM2: A unified 3D medical vision-language model for multimodal reasoning and prompt-driven segmentation".



## Model Zoo

We provide the following models weights on huggingface:


## 🤗 Gradio Demos

We provide a script that implements interactive chat using gradio, which requires installing `gradio`. You can try it to build a local chat interface quickly.
```shell
PYTHONPATH=. python projects/sa2va/gradio/app.py ByteDance/Sa2VA-4B
```



## Environment

Use `uv` to manage dependencies. Run `uv sync` to install everything, choosing the extra based on your model family:
- `uv sync --extra=legacy` for InternVL2.5 or earlier models (legacy Transformers).
- `uv sync --extra=latest` for newer models (latest Transformers).


## 🚀 Quick Start




## Training


## Evaluation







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