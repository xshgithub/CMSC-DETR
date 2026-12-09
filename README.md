# CMSC-DETR

PyTorch implementation of **CMSC-DETR: A Cross-Modal Structure-Consistency-Preserving Detection Transformer for Ocean Eddy Detection**.

CMSC-DETR detects mesoscale ocean eddies from four co-registered remote-sensing fields: sea level anomaly (SLA), sea surface height (SSH), sea surface temperature (SST) and chlorophyll-a concentration (CHL). It introduces a spatial-structure alignment guidance (SSAG) module that uses SLA-derived wavelet contour and directional-gradient priors to align modality-specific features, and a dynamic structure-consistency fusion (DSCF) module that assigns spatially adaptive modality weights before transformer decoding.

## Repository contents

- `models/dqdetr/` - backbone, DWT/SSAG/DSCF modules and the DQ-DETR-style decoder.
- `config/multi_sea.py` - configuration for the four-modality CMSC-DETR model.
- `datasets/` - multimodal dataset loaders and transforms.
- `scripts/` - training and evaluation shell scripts.
- `tests/` and `tools/` - unit tests and visualization utilities.
- `quick_test.py` - a small smoke test that needs no dataset, pretrained weights or GPU.

## Requirements

- Linux is recommended. Training and evaluation require an NVIDIA GPU with CUDA because the deformable-attention operator is compiled from source.
- Python 3.9+ and PyTorch.

Python dependencies are listed in `requirements.txt`. The main packages are `torch`, `torchvision`, `pytorch-wavelets`, `timm`, `numpy`, `scipy`, `opencv-python`, `Pillow`, `matplotlib`, `PyYAML`, `addict`, `yapf` and `termcolor`.

## Installation

Linux (recommended):

```sh
conda create -n cmsc-detr python=3.9 -y
conda activate cmsc-detr
bash install.sh
```

`install.sh` installs PyTorch (CUDA 12.4), the Python dependencies in `requirements.txt`, and the deformable-attention CUDA operator.

Manual installation:

```sh
conda create -n cmsc-detr python=3.9 -y
conda activate cmsc-detr
pip install torch torchvision   # choose the version matching your CUDA driver
pip install -r requirements.txt
cd models/dqdetr/ops
python setup.py build install
python test.py
cd ../../..
```

## Quick test

The quick test builds the CMSC-DETR multimodal backbone and runs one forward pass on synthetic inputs. It needs no dataset, no pretrained weights and no GPU.

```sh
python quick_test.py
```

Expected output prints the number of parameters and the four fused feature-map shapes

```text
(1, 256,  H/4, W/4)
(1, 512,  H/8, W/8)
(1, 1024, H/16, W/16)
(1, 2048, H/32, W/32)
```

followed by `Quick test passed.`

## Dataset preparation

The `--dataset_file sea` loader expects a COCO-style multimodal dataset with the following layout:

```text
<root>/
  sla/train/*.jpg
  sla/test/*.jpg
  ssh/train/*.jpg
  ssh/test/*.jpg
  sst/train/*.jpg
  sst/test/*.jpg
  chl/train/*.jpg
  chl/test/*.jpg
  annotations/instances_train2017.json
  annotations/instances_test2017.json
```

The dataset used in the paper is documented at https://github.com/huanglab-research/Mesoscale-Eddy-Dataset.

## Training

```sh
bash scripts/train_cmsc.sh /path/to/dataset logs/CMSC-DETR
```

This launches four-modality training with `config/multi_sea.py` (batch size 2, 100 epochs, learning-rate drop at epoch 80), matching the settings reported in the paper.

## Evaluation

```sh
bash scripts/eval_cmsc.sh /path/to/dataset /path/to/checkpoint.pth logs/CMSC-DETR_eval
```

## Expected results

On the paper's western-Pacific (Area-A) and western-Atlantic (Area-B) test splits, the four-modality CMSC-DETR reaches:

| Region | mAP50 | mAP50:95 |
| --- | --- | --- |
| Area-A | 85.6 | 50.5 |
| Area-B | 91.0 | 68.4 |

## License

This project is released under the [MIT License](LICENSE). Portions of the code are derived from DQ-DETR and DINO and remain subject to their respective licenses; see the header comments in the source files and the Acknowledgements section below.

## Citation

If you use this code, please cite the paper. The manuscript is currently under review; update the journal, volume, and pages once it is published.

```bibtex
@misc{xue2026cmsc,
  title={CMSC-DETR: A Cross-Modal Structure-Consistency-Preserving Detection Transformer for Ocean Eddy Detection},
  author={Xue, Shuhao and Huo, Yadong and Wang, Xiaodong and Huang, Lei},
  note={Manuscript under review at Computers \& Geosciences},
  year={2026}
}
```

## Contact

- Shuhao Xue - xsh371328@stu.ouc.edu.cn
- Lei Huang - huangl@ouc.edu.cn

## Acknowledgements

This code builds on [DQ-DETR](https://github.com/hoiliu-0801/DQ-DETR) and [DINO](https://github.com/IDEA-Research/DINO). We thank their authors for releasing the code.
