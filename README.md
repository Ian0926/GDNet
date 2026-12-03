# GDNet

Official PyTorch implementation of **Decoupling Fine Detail and Global Geometry for Compressed Depth Map Super-Resolution** (CVPR 2025). [Paper](https://arxiv.org/abs/2411.03239)

GDNet reconstructs high-resolution depth from an aligned RGB image and compressed low-resolution depth. The included configs target Compressed-NYU ×8.

## Installation

Run from the repository root with Python 3.10 and CUDA 12.4.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

## Data

Arrange the dataset as shown, or set `--data_path` to your split directory. [Download Compressed-NYU](https://drive.google.com/file/d/1Ilx8U0rZhhdoq1kMbcyKG0c3ZtcKgQj3/view)

```text
data/NYUv2/official_splits/
├── train/<scene>/  frame.jpg  frame.png  frame_8.npy
└── test/<scene>/   frame.jpg  frame.png  frame_8.npy
```

Each scene contains aligned RGB JPEGs, ground-truth depth PNGs, and 2-D low-resolution depth arrays in `*_8.npy`. Both depth inputs use millimeters. The loader sorts each file type by name and pairs entries by position. For evaluation, use image dimensions divisible by 32.

## Training

Save the backbone weights to `pretrained/swin_large_patch4_window7_224_22k.pth`. [Download Swin-L weights](https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_large_patch4_window7_224_22k.pth)

```bash
CUDA_VISIBLE_DEVICES=0 python RWNet/train.py @configs/train_8.txt
```

## Evaluation

Set `--checkpoint_path` to a full GDNet checkpoint, such as the best checkpoint saved in `logs/gdnet_x8/`.

```bash
CUDA_VISIBLE_DEVICES=0 python RWNet/eval.py @configs/eval_8.txt \
  --checkpoint_path trained_models/gdnet_nyu_x8.pth
```

Evaluation reports RMSE and MAE in meters and saves depth maps to `vis_results/`.

## Acknowledgements

GDNet builds on Swin Transformer and PixelFormer. [Swin Transformer](https://github.com/microsoft/Swin-Transformer) · [PixelFormer](https://github.com/ashutosh1807/PixelFormer)

## Citation

```bibtex
@inproceedings{zheng2025gdnet,
  title     = {Decoupling Fine Detail and Global Geometry for Compressed Depth Map Super-Resolution},
  author    = {Zheng, Huan and Han, Wencheng and Shen, Jianbing},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2025}
}
```
