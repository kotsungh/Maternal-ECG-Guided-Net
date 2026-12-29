# MEG-Net: Maternal ECG-Guided Neural Network for Fetal ECG Extraction

[![Paper](https://img.shields.io/badge/Paper-BSPC%202025-b31b1b)](https://doi.org/10.1016/j.bspc.2024.106793)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.bspc.2024.106793-blue)](https://doi.org/10.1016/j.bspc.2024.106793)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.2-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official PyTorch implementation of

> **Maternal ECG-guided neural network for improved fetal electrocardiogram extraction**<br>
> Ko-Tsung Hsu, Trong N. Nguyen, Anita N. Krishnan, Rathinaswamy Govindan, Raj Shekhar<br>
> *Biomedical Signal Processing and Control*, vol. 99, 106793, 2025. [[Paper]](https://doi.org/10.1016/j.bspc.2024.106793)

## Overview

Electrodes on the maternal abdomen record a mixture of the maternal ECG, the much weaker fetal ECG, and noise. The two ECGs overlap in time and frequency, and extraction is hardest when a fetal QRS complex coincides with a maternal one.

Most learning-based methods work from the abdominal signal alone. MEG-Net also takes the maternal ECG as an explicit reference, bringing the idea behind adaptive noise cancellation into a fully learned model. It regresses the fetal ECG **waveform**, not only the R-peak locations.

<p align="center">
  <img src="assets/megnet_architecture.svg" alt="MEG-Net architecture" width="100%">
</p>

- **Two encoders.** The abdominal ECG (kernel size 7) and maternal ECG (kernel size 5) are encoded in parallel over six spatial levels.
- **Subtraction guidance.** At each level, the maternal features `M` are subtracted from the abdominal features `A`. The result, `tanh(A − M)`, is concatenated with `A` and passed to the next level.
- **Decoder.** Transposed convolutions with skip connections from the abdominal encoder reconstruct a 1 × 1024 fetal ECG window.

## Results

All values are as reported in the paper. ACC, SEN, F1 and PPV (%) score fetal R-peak detection with a ±50 ms tolerance. **Bold** marks the best value in each column.

### ADFECGDB (leave-one-out cross-validation, average of 5 subjects)

| Method | ACC | SEN | F1 | PPV |
|:--|:-:|:-:|:-:|:-:|
| LMS | 91.49 | 97.25 | 95.53 | 93.88 |
| RLS | 91.12 | 97.16 | 95.32 | 93.57 |
| TS<sub>pca</sub> | 91.42 | 96.01 | 95.51 | 95.03 |
| fastICA | 84.45 | 94.56 | 91.43 | 88.55 |
| EKF | 88.89 | 94.33 | 94.11 | 93.90 |
| Null-coherence | 92.21 | 97.75 | 95.91 | 94.16 |
| W-Net | 95.62 | 96.72 | 97.72 | 98.74 |
| Attention CycleGAN | 92.80 | 94.55 | 96.21 | 97.97 |
| CSGSA-Net | 87.30 | 90.18 | 93.07 | 96.69 |
| FR-Net | 92.70 | 93.69 | 96.17 | 98.82 |
| **MEG-Net (ours)** | **97.30** | **98.36** | **98.62** | **98.87** |

### FECGSYNDB (trained on subjects 1–7, tested on subjects 8–10)

| Method | ACC | SEN | F1 | PPV | R<sub>xy</sub> | SSIM | PSNR (dB) |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| LMS | 76.23 | 86.07 | 83.84 | 82.20 | 0.67 | 0.74 | 18.69 |
| RLS | 76.35 | 86.08 | 83.89 | 82.30 | 0.68 | 0.74 | 18.77 |
| TS<sub>pca</sub> | 76.04 | 86.77 | 84.13 | 82.05 | 0.70 | 0.76 | 19.95 |
| fastICA | 63.92 | 80.04 | 75.56 | 72.09 | 0.56 | 0.62 | 15.42 |
| EKF | 63.04 | 80.43 | 74.48 | 69.78 | 0.50 | 0.70 | 17.26 |
| Null-coherence | 77.24 | 86.84 | 84.56 | 82.88 | 0.75 | 0.80 | 24.05 |
| W-Net | 87.32 | 89.45 | 90.99 | 94.85 | 0.91 | 0.93 | 28.93 |
| CSGSA-Net | 73.74 | 78.55 | 83.66 | 90.71 | 0.74 | 0.80 | 19.05 |
| FR-Net | 87.76 | 89.41 | **92.91** | **97.56** | **0.94** | 0.94 | 25.58 |
| **MEG-Net (ours)** | **89.58** | **91.96** | 92.81 | 95.15 | **0.94** | **0.96** | **37.03** |

### PCDB (trained on ADFECGDB, no fine-tuning, average of 25 recordings)

| Method | ACC | SEN | F1 | PPV |
|:--|:-:|:-:|:-:|:-:|
| LMS | 75.07 | 85.92 | 83.31 | 81.05 |
| RLS | 75.97 | 86.43 | 84.08 | 82.03 |
| TS<sub>pca</sub> | **79.62** | **88.30** | **87.07** | **85.99** |
| fastICA | 63.73 | 76.62 | 73.04 | 70.05 |
| EKF | 68.71 | 77.56 | 76.62 | 76.15 |
| Null-coherence | 77.28 | 87.39 | 84.96 | 82.80 |
| W-Net | 69.75 | 73.05 | 74.47 | 76.49 |
| Attention CycleGAN | 70.98 | 75.68 | 77.06 | 78.71 |
| CSGSA-Net | 72.69 | 78.60 | 80.26 | 82.45 |
| FR-Net | 69.27 | 72.95 | 74.52 | 76.50 |
| MEG-Net (ours) | 73.29 | 76.19 | 78.18 | 80.81 |

PCDB has no fetal waveform ground truth, so the learned models were transferred from ADFECGDB. In this cross-dataset setting, the best conventional method (TS<sub>pca</sub>) outperforms all learning-based methods. Section 4 of the paper discusses why.

## Repository structure

```text
├── models/meg_net.py    # MEG-Net architecture
├── dataset.py           # Dataset class for windowed .mat files
├── engine_train.py      # Training loop, checkpointing, early stopping
├── main_train.py        # Training entry point
└── util/util.py         # .mat file reader
```

## Installation

The paper's experiments used Python 3.9, PyTorch 2.1.2 and a single NVIDIA RTX 2070 Super (8 GB). Training requires a CUDA GPU.

```bash
git clone https://github.com/kotsungh/Maternal-ECG-Guided-Net.git
cd Maternal-ECG-Guided-Net

conda create -n megnet python=3.9 -y
conda activate megnet
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Please use the pinned PyTorch version. With PyTorch 2.6 or later, resuming from a checkpoint fails, and on Windows distributed training crashed in our test with PyTorch 2.11.

## Data preparation

### 1. Download

| Dataset | Used for | Maternal reference channel |
|:--|:--|:--|
| [FECGSYNDB](https://physionet.org/content/fecgsyndb/1.0.0/) | Training and testing | Yes (channels 33–34) |
| [ADFECGDB](https://physionet.org/content/adfecgdb/1.0.0/) | Training and testing | Not included |
| [PCDB, Challenge 2013 Set A](https://physionet.org/content/challenge-2013/1.0.0/) | Testing only | Not included |

### 2. Preprocess

Following Section 2.2 of the paper:

1. Resample to 250 Hz.
2. Band-pass filter from 3 to 100 Hz.
3. Band-stop filter at 50 Hz and 60 Hz.
4. Split into windows of 1024 samples (about 4.1 s).
5. Normalize with a Z-score transform.

### 3. Save as `.mat`

Save each window as one `.mat` file containing:

| Variable | Shape | Description |
|:--|:--|:--|
| `ab_ecg` | 1 × 1024 | Abdominal ECG (input) |
| `m_ecg` | 1 × 1024 | Maternal ECG (guidance input) |
| `f_ecg` | 1 × 1024 | Fetal ECG (target) |
| `f_refs` | any | Fetal R-peak reference (must be present; not used by the training loss) |

Put the files in `train/` and `val/` at the repository root. For ADFECGDB, hold out one subject per fold. Preprocessing and evaluation scripts are not part of this repository.

## Training

Create the checkpoint folder once, then launch training on a single GPU:

```bash
mkdir params
torchrun --nproc_per_node=1 main_train.py --num_epochs 1000 --batch_size 16
```

The data, log and checkpoint paths in `main_train.py` use Windows separators. On Linux or macOS, change `.\train`, `.\val`, `.\runs` and `.\params` to forward slashes first. Multi-GPU training is not supported in this release.

| Argument | Default | Description |
|:--|:-:|:--|
| `--num_epochs` | 500 | Maximum number of epochs (1000 in the paper) |
| `--batch_size` | 16 | Batch size |
| `--depth` | 6 | Number of spatial levels |
| `--signal_dim` | 1024 | Window length in samples |
| `--abecg_kernel_size` | 7 | Kernel size of the abdominal encoder and decoder |
| `--mecg_kernel_size` | 5 | Kernel size of the maternal encoder |
| `--base_channels` | 16 | Channels at the first level, doubled at each level |

The model is trained with an L1 (MAE) loss and Adam (learning rate 1e-3, weight decay 1e-4). The learning rate is halved after 10 epochs without improvement, and training stops early after 25. The best model is saved to `params/`. To follow the loss curves:

```bash
tensorboard --logdir runs
```

## Using the model

```python
import torch
from models.meg_net import MaternalEcgGuidedNet

model = MaternalEcgGuidedNet(n_depths=6, signal_dim=1024).eval()

abecg = torch.randn(1, 1, 1024)  # abdominal ECG: (batch, channel, samples)
mecg = torch.randn(1, 1, 1024)   # maternal ECG

with torch.no_grad():
    fecg = model(abecg, mecg)    # fetal ECG: (1, 1, 1024)
```

To use your own trained weights, load the `MODEL_STATE_DICT` entry of the checkpoint with `model.load_state_dict(...)`. Pretrained weights are not included.

## Citation

If you find this work useful, please cite:

```bibtex
@article{hsu2025megnet,
  title   = {Maternal {ECG}-guided neural network for improved fetal electrocardiogram extraction},
  author  = {Hsu, Ko-Tsung and Nguyen, Trong N. and Krishnan, Anita N. and Govindan, Rathinaswamy and Shekhar, Raj},
  journal = {Biomedical Signal Processing and Control},
  volume  = {99},
  pages   = {106793},
  year    = {2025},
  doi     = {10.1016/j.bspc.2024.106793}
}
```

Please also cite the datasets you use, following the instructions on their PhysioNet pages.

## Acknowledgements

This work was supported in part by the National Institute of Child Health and Human Development under grant R41HD109072. We thank the creators of FECGSYNDB, ADFECGDB and the PhysioNet/Computing in Cardiology Challenge 2013 for making their data public.

## License

The code is released under the [MIT License](LICENSE). It is intended for research use and is not a medical device.

For questions, please [open an issue](https://github.com/kotsungh/Maternal-ECG-Guided-Net/issues).
