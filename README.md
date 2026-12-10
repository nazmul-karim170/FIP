<h1 align="center">Fisher Information guided Purification against Backdoor Attacks</h1>

<p align="center">
  <a href="https://doi.org/10.1145/3658644.3690250"><img src="https://img.shields.io/badge/ACM%20CCS-2024-1f6feb" alt="ACM CCS 2024"></a>
  <a href="https://arxiv.org/abs/2409.00863"><img src="https://img.shields.io/badge/arXiv-2409.00863-b31b1b.svg?logo=arXiv" alt="arXiv"></a>
  <a href="https://doi.org/10.1145/3658644.3690250"><img src="https://img.shields.io/badge/DOI-10.1145%2F3658644.3690250-blue" alt="DOI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT"></a>
</p>

<p align="center">
  <a href="https://nazmul-karim170.github.io/">Nazmul Karim</a><sup>*</sup>,
  Abdullah Al Arafat<sup>*</sup>,
  Adnan Siraj Rakin,
  Zhishan Guo,
  Nazanin Rahnavard<br>
  <sup>*</sup>Equal contribution
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2409.00863"><b>Paper (arXiv)</b></a> |
  <a href="https://doi.org/10.1145/3658644.3690250"><b>ACM DL</b></a> |
  <a href="#citation"><b>BibTeX</b></a>
</p>

**TL;DR.** Backdoored networks converge to *sharper* minima than benign ones: the loss Hessian has a larger top eigenvalue and a larger trace. **FIP** removes a backdoor by fine-tuning the model on a small clean set (for example, 1% of the training data) towards a *smoother* minimum. It does this with two Fisher-information regularizers:
* a Tr(F) penalty, which bounds the spectral norm of the Hessian;
* a clean-accuracy retainer, which uses the diagonal of the Fisher information matrix (FIM) to keep the parameters that matter for clean data close to their original values.

A fast variant, **f-FIP**, fine-tunes only the singular values of each layer and is about 5x faster. Across 5 tasks, 11 datasets and 14 attacks, FIP lowers the attack success rate (ASR) by **95.86%** on average on CIFAR-10 while giving up only **2.28%** clean accuracy (Table 1).

<p align="center"><img src="assets/fip_analysis.png" width="850" alt="Smoothness analysis of benign vs backdoor models"></p>

## Method

<p align="center"><img src="docs/assets/fip_method.svg" width="900" alt="FIP method overview"></p>

The purification objective (paper Eq. 8) is

```
min_θ  L(θ) + η_F · Tr(F) + (η_r / 2) · Σ_i diag(F_0)_i (θ_i − θ_0,i)²
```

* `θ_0` is the backdoored model, and `F_0` is its FIM, computed once on the clean set.
* By Lemma 1, `Tr(F)` approximates `Tr(H)`, which upper-bounds the spectral norm of the Hessian `σ(H)`.
* f-FIP (Eq. 9) writes each layer as `θ_i = U_i Σ_i V_iᵀ`, freezes `U_i` and `V_i`, and learns only the shift of the singular values.

<details>
<summary>Overview figure from the paper</summary>
<p align="center"><img src="assets/fip_summary.png" width="850" alt="FIP overview"></p>
</details>

## Results

**Table 1 (CIFAR-10 block)** of the paper, copied exactly. Each cell is **ASR / ACC (%)**. The models are trained with a 10% poison rate.

| Attack | No Defense | ANP | I-BAU | AWM | FT-SAM | RNP | **FIP (ours)** |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Benign | 0 / 95.21 | 0 / 92.28 | 0 / 93.98 | 0 / 93.56 | 0 / 93.80 | 0 / 93.16 | **0 / 94.10** |
| Badnets | 100 / 92.96 | 6.87 / 86.92 | 2.84 / 85.96 | 9.72 / 87.85 | 3.74 / 86.17 | 2.75 / 88.46 | **1.86 / 89.32** |
| Blend | 100 / 94.11 | 5.77 / 87.61 | 7.81 / 89.10 | 6.53 / 89.64 | 2.13 / 88.93 | 0.91 / 91.53 | **0.38 / 92.17** |
| Troj-one | 100 / 89.57 | 5.78 / 84.18 | 8.47 / 85.20 | 7.91 / 87.50 | 5.41 / 86.45 | 3.84 / 87.39 | **2.64 / 87.21** |
| Troj-all | 100 / 88.33 | 4.91 / 84.95 | 9.53 / 84.89 | 9.82 / 84.97 | 3.42 / 84.60 | 4.02 / 85.80 | **2.79 / 86.10** |
| SIG | 100 / 88.64 | 2.04 / 84.92 | 1.37 / 83.60 | 2.12 / 83.57 | 0.73 / 83.38 | 0.51 / 86.46 | **0.92 / 86.73** |
| Dyn-one | 100 / 92.52 | 8.73 / 88.61 | 7.78 / 86.26 | 6.48 / 88.16 | 3.35 / 88.41 | 8.61 / 90.05 | **1.17 / 90.97** |
| Dyn-all | 100 / 92.61 | 7.28 / 88.32 | 8.19 / 84.51 | 6.30 / 89.74 | 2.46 / 87.72 | 10.57 / 90.28 | **1.61 / 91.19** |
| CLB | 100 / 92.78 | 5.83 / 89.41 | 3.41 / 85.07 | 5.78 / 86.70 | 1.89 / 87.18 | 6.12 / 90.38 | **2.04 / 91.37** |
| CBA | 93.20 / 90.17 | 25.80 / 86.79 | 24.11 / 85.63 | 26.72 / 85.05 | 18.81 / 85.58 | 17.72 / 86.40 | **14.60 / 86.97** |
| FBA | 100 / 90.78 | 11.95 / 86.90 | 16.70 / 87.42 | 10.53 / 87.35 | 10.36 / 87.06 | 9.48 / 87.63 | **6.21 / 87.30** |
| LIRA | 99.25 / 92.15 | 6.34 / 87.47 | 8.51 / 89.61 | 6.13 / 87.50 | 3.93 / 88.70 | 11.83 / 87.59 | **2.53 / 89.82** |
| WaNet | 98.64 / 92.29 | 9.81 / 88.70 | 7.18 / 89.24 | 8.72 / 85.94 | 2.96 / 87.45 | 8.10 / 90.26 | **2.38 / 89.67** |
| ISSBA | 99.80 / 92.80 | 10.76 / 85.42 | 9.82 / 89.20 | 9.48 / 88.03 | 3.68 / 88.51 | 7.58 / 88.62 | **4.24 / 90.18** |
| BPPA | 99.70 / 93.82 | 13.94 / 89.23 | 10.46 / 88.42 | 9.94 / 89.68 | 7.40 / 89.94 | 9.74 / 91.37 | **5.14 / 92.84** |
| **Avg. drop** | - | 90.34↓ / 4.57↓ | 90.75↓ / 4.96↓ | 90.31↓ / 4.42↓ | 94.29↓ / 4.53↓ | 92.06↓ / 2.95↓ | **95.86↓ / 2.28↓** |

Table 1 also reports GTSRB, Tiny-ImageNet and ImageNet. On GTSRB, FIP reduces ASR by **97.51%** on average and loses **1.47%** ACC on average. The paper also evaluates other tasks:

| Task | Paper table |
|---|---|
| Multi-label classification (VOC07, VOC12, MS-COCO) | Table 2 |
| Video action recognition (UCF-101, HMDB-51) | Table 3 |
| 3D point-cloud classification (ModelNet40) | Table 4 |
| Language generation (WMT2014 En-De, OpenSubtitles2012) | Table 5 |

<p align="center"><img src="assets/fip_results.png" width="850" alt="FIP results"></p>

<details>
<summary>More figures: eigenvalues during purification, runtime and t-SNE</summary>
<p align="center"><img src="assets/fip_purification_and_runtime.png" width="850" alt="Eigenvalue during purification and runtime"></p>
<p align="center"><img src="assets/fip_tsne_plot.png" width="850" alt="t-SNE"></p>
</details>

## Installation

```bash
git clone https://github.com/nazmul-karim170/FIP.git
cd FIP
conda create -n fip-env python=3.10 -y
conda activate fip-env
pip install -r requirements.txt   # torch, torchvision, numpy, scipy, tqdm, ...
```

`src/Remove_Backdoor_FIP.py` also imports `pandas`. If `pandas` is not already installed, run `pip install pandas`.

## Data preparation

* **CIFAR-10**: downloaded automatically by `torchvision` into `--data-dir` (default `../data`, relative to `src/`). Run all scripts from inside `src/`, because they read `./data/cifar_shuffle.txt` and `./trigger/`.
* **Other datasets used in the paper:**
  * [GTSRB](https://kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign/data)
  * [Tiny-ImageNet](https://www.kaggle.com/datasets/nikhilshingadiya/tinyimagenet200)
  * [ImageNet](https://www.kaggle.com/c/imagenet-object-localization-challenge/data)
  * [UCF-101](https://www.kaggle.com/datasets/pevogam/ucf101) and [HMDB51](https://www.kaggle.com/datasets/easonlll/hmdb51)
  * [MS-COCO](https://www.kaggle.com/datasets/sabahesaraki/2017-2017) and [Pascal VOC](https://www.kaggle.com/datasets/gopalbhattrai/pascal-voc-2012-dataset)
  * [ModelNet40](https://www.kaggle.com/datasets/balraj98/modelnet40-princeton-3d-object-dataset)
  * [WMT2014 En-De](https://www.kaggle.com/datasets/mohamedlotfy50/wmt-2014-english-german) and [OpenSubtitles2012](https://opus.nlpl.eu/OpenSubtitles/corpus/version/OpenSubtitles)

  For these datasets, change the data loader and the transforms in the scripts.

## Usage

> These commands come from the original README. They were **not re-run** for this documentation update.

### 1. Create benign or backdoored models (CIFAR-10)

```bash
cd src
# benign model
python train_backdoor_cifar.py --poison-type benign --output-dir /folder/to/save --gpuid 0
# Blend attack with a 10% poison rate
python train_backdoor_cifar.py --poison-type blend --poison-rate 0.10 --output-dir /folder/to/save --gpuid 0
```

`--poison-type` accepts `badnets`, `blend`, `SIG`, `TrojanNet`, `CLB`, `Dynamic`, `FC` and `benign`.

The paper's settings for the other tasks:
* **GTSRB, Tiny-ImageNet, ImageNet:** use the same pipeline with dataset-specific trigger sizes and poison rates (see the caption of Table 1). For ImageNet, start from the torchvision ResNet-50 weights and train on clean plus poisoned data for 20 epochs.
* **Action recognition:** [Video-Backdoor-Attack](https://github.com/ShihaoZhaoZSH/Video-Backdoor-Attack).
* **Object detection:** [SSD tutorial](https://github.com/sgrvinod/a-PyTorch-Tutorial-to-Object-Detection), with trigger selection and label poisoning from [Clean-Image Backdoor](https://openreview.net/pdf?id=rFQfjDC9Mt) (Algorithms 1 and 2).
* **3D point clouds:** [PCBA](https://github.com/zhenxianglance/PCBA).
* **Language generation:** [backdoor_nlg](https://github.com/ShannonAI/backdoor_nlg).

### 2. Purify with FIP

```bash
cd src
# remove the backdoor using 1% clean validation data
python Remove_Backdoor_FIP.py --poison-type blend --val-ratio 0.01 --checkpoint /path/to/backdoor/model.th --gpuid 0
```

The validation-size flag is `--val-ratio`. The previous README used `--val-frac`, which this script does not accept. The script prints ASR and ACC before purification and then every `--epoch-aggregation` iterations. It saves the purified weights and an `.npz` of the loss and accuracy curves to `--output-dir`.

Main arguments, with their defaults:

| Flag | Default |
|---|---|
| `--lr` | 0.005 |
| `--nb-epochs` | 2000 iterations |
| `--epoch-aggregation` | 500 |
| `--reg_F` (η_F) | 0.5 |

### 3. Smoothness (Hessian) analysis

```bash
cd "Smoothness Analysis"
python hessian_analysis.py --resume /path/to/model.th
```

This step uses a vendored copy of PyHessian. Recent PyTorch versions print many warnings with it.

### 4. Adaptive attacks (the attacker knows about FIP)

```bash
cd src
python train_backdoor_with_spect_regul.py --reg_F 0.01   # backdoor training with the FIP smoothness regulariser
python train_backdoor_with_sam.py --rho 3                # backdoor training with SAM (use rho > 2)
```

Tighter smoothness constraints make it harder to find a minimum that suits both the clean and the backdoor distributions.

## Pretrained models

No pretrained or backdoored checkpoints are released. Create them with step 1.

## Repository structure

```
FIP/
├── src/
│   ├── train_backdoor_cifar.py           # benign / backdoored model training (CIFAR-10)
│   ├── Remove_Backdoor_FIP.py            # FIP purification
│   ├── Regularizer.py                    # Fisher-based regularisers (CDA_Regularizer)
│   ├── train_backdoor_with_spect_regul.py# adaptive attack: smoothness-regularised backdoor training
│   ├── train_backdoor_with_sam.py        # adaptive attack: SAM backdoor training
│   ├── poison_cifar.py, data_loader.py, data/   # triggers, poisoning, loaders
│   ├── networks/                         # ResNet and other CIFAR models (svd_layers.py: spectral layers)
│   ├── sam.py, sam_model/, utility/      # SAM optimiser and helpers
│   └── trigger/                          # pre-computed trigger patterns
├── Smoothness Analysis/                  # Hessian eigen-spectrum analysis (vendored PyHessian)
├── assets/                               # paper figures
└── docs/assets/fip_method.svg            # method diagram
```

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{karim2024fisher,
  title     = {Fisher Information guided Purification against Backdoor Attacks},
  author    = {Karim, Nazmul and Arafat, Abdullah Al and Rakin, Adnan Siraj and Guo, Zhishan and Rahnavard, Nazanin},
  booktitle = {Proceedings of the 2024 ACM SIGSAC Conference on Computer and Communications Security (CCS)},
  year      = {2024},
  publisher = {ACM},
  doi       = {10.1145/3658644.3690250}
}
```

The same metadata is in [`CITATION.cff`](CITATION.cff).

## Related work by the authors

* [NFT](https://github.com/nazmul-karim170/NFT): Augmented Neural Fine-Tuning for Efficient Backdoor Purification (ECCV 2024).
* [Natural-Gradient-Finetuning-Trojan-Defense](https://github.com/nazmul-karim170/Natural-Gradient-Finetuning-Trojan-Defense): Efficient Backdoor Removal Through Natural Gradient Fine-tuning (arXiv:2306.17441).

## Acknowledgements

This code builds on:
* [PyHessian](https://github.com/amirgholami/PyHessian) (vendored in `Smoothness Analysis/pyhessian`, with its original header kept);
* [SAM](https://github.com/davda54/sam);
* [ANP](https://github.com/csdongxian/ANP_backdoor);
* [pytorch-cifar](https://github.com/kuangliu/pytorch-cifar).

We thank the authors of these projects and of the attack and baseline implementations listed above.

## License

Released under the [MIT License](LICENSE). Vendored third-party code keeps its original notices.
