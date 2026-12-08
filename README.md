# Physics-Constrained Few-Shot Multimodal Foundation Models for Cross-Geographic Crop Stress Monitoring

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-311/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0-red.svg)](https://pytorch.org/)

Code accompanying the manuscript *Physics-Constrained Few-Shot Multimodal Foundation Models for Cross-Geographic Crop Stress Monitoring: A Multi-Country UAV Benchmark* (in preparation).

**Author:** Sharon Christa, Amity School of Engineering and Technology, Amity University Bengaluru, India. Questions and bug reports: please open an issue on this repository.

---

## Overview

The repository holds a multi-country UAV crop stress benchmark spanning hyperspectral (HSI), multispectral (MS) and RGB sensing across India, USA, Turkey and Sri Lanka. It has two layers:

1. **Frozen-encoder baselines (complete).** Supervised, few-shot, uncertainty and transfer experiments that use frozen backbones (a spectral MLP, HyperSL and Prithvi-EO-2.0) with lightweight heads.
2. **Physics-guided JEPA adapters (under evaluation).** Small trainable adapters on frozen HyperSL and Prithvi-EO-2.0 backbones, trained with a JEPA objective whose masking follows physiologically meaningful spectral regions (HSI) or high-NDVI patches (MS). The code is in `physics_jepa_hypersl.py` and `prithvi_jepa_ms.py`. **No results for these adapters are reported here yet.**

## Results of the frozen-encoder baselines

| Branch | Task | Result |
|---|---|---|
| HSI (SpectralMLP) | Groundnut water stress, supervised | 98.41% accuracy |
| HSI (SpectralMLP, frozen) | Prototypical few-shot, 1000 episodes | 94.33% (1-shot), 97.75% +/- 0.11% (5-shot), 98.13% (10-shot), 98.24% (20-shot) |
| HSI (GP head on HyperSL embeddings) | Calibrated uncertainty | 99.85% accuracy, ECE 0.0084 |
| MS (frozen Prithvi-EO-2.0, linear probe) | Cross-crop transfer, India | 97.90% maize to paddy, 99.92% paddy to maize |
| MS (frozen Prithvi-EO-2.0, linear probe) | Cross-geographic transfer | 99.20% India to Turkey |
| RGB (DensityNet) | Paddy panicle counting | MAE 7.39, RMSE 11.42, RelMAE 0.244 |
| HSI (frozen SpectralMLP) | Cross-crop transfer, groundnut to wheat | 50.15% (chance level; negative result) |

**Notes on interpretation**

- Only the Turkey maize data carries real stress annotations. Stress labels for the India and Sri Lanka multispectral data are vegetation-index ensemble labels. High transfer accuracy on those labels partly reflects how the labels are defined, and should not be read as agreement with independent ground truth.
- The UMN wheat labels are a yield proxy (high versus low yield), not water stress.
- The groundnut-to-wheat result shows that a frozen single-crop spectral encoder does not transfer across crops, which motivates the foundation-model and adapter approach above.
- Cross-crop MS transfer runs on a small set of tiles. Treat the near-perfect figures with care until they are repeated with spatially separated train and test splits.

## Repository structure

```
agri-fm-water-stress/
├── README.md, README_data.md, README_models.md, LICENSE
├── environment.yml, requirements.txt, setup.sh
├── encoders/                    # Prithvi, SAM2 and SpectralGPT encoder wrappers
├── hsi_dataset.py, ms_dataset.py, rgb_dataset.py, rgb_fast_dataset.py
├── hsi_encoder.py, preprocess.py, reprocess_hsi.py, fix_wheat.py
├── train_mlp_baseline.py        # SpectralMLP supervised training
├── few_shot_eval.py             # Prototypical few-shot evaluation
├── gp_uncertainty_head.py       # Sparse GP classifier on HyperSL embeddings
├── prithvi_ms_finetune.py       # Prithvi-EO-2.0 linear probe, cross-crop
├── cross_geo_eval_v2.py         # Cross-geographic transfer (India, Turkey, Sri Lanka)
├── wheat_transfer_eval.py       # Groundnut to wheat transfer
├── train_rgb_v2.py              # DensityNet panicle counting
├── physics_jepa_hypersl.py      # Physics-constrained spectral JEPA on HyperSL (under evaluation)
├── prithvi_jepa_ms.py           # Spatial-physics JEPA on Prithvi-EO-2.0 (under evaluation)
├── train_ms_pretrain.py, cross_modal_eval.py   # Contrastive MS pretraining and its probe
├── generate_figures.py, generate_figures_6_7.py
├── figures/
├── checkpoints/, logs/          # Created at run time (contents are not tracked)
```

Older exploratory scripts (`cross_geo_eval.py`, `train_hsi.py`, `train_rgb_counting.py`, `inspect_*.py`, `diagnose_nan.py`) are kept for reference.

## Datasets

All datasets are publicly available or released by their providers. Download instructions are in `README_data.md`.

| Dataset | Country | Modality | Crop | Source |
|---|---|---|---|---|
| Groundnut water stress | India | HSI, 282-band | Groundnut | TIAND |
| UMN wheat | USA | HSI, 190-band | Wheat | UMN Data Repository |
| Zenodo maize | Turkey | MS, 6-band | Maize | [Zenodo 22062459](https://zenodo.org/records/22062459) |
| Paddy MS | Sri Lanka | MS, 4-band | Paddy | [Mendeley Data](https://doi.org/10.17632/h8s5mn52j6.1) |
| Maize and paddy MS | India | MS, 5-band | Maize, paddy | TIAND |
| Paddy panicle RGB | India | RGB | Paddy | TIAND |

## Pretrained backbones

The backbones are not included in this repository and must be downloaded separately. Exact file names and locations are in `README_models.md`.

| Model | Parameters | Source |
|---|---|---|
| HyperSL | 9.49M | Kong et al., IEEE TGRS 2025, [doi:10.1109/TGRS.2025.3566205](https://doi.org/10.1109/TGRS.2025.3566205) |
| Prithvi-EO-2.0 | 300M | [Hugging Face](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0) |

Trained checkpoints from this study (SpectralMLP, DensityNet, GP head) are not included in the repository.

## Installation

The scripts resolve data, model, checkpoint and log paths under `~/agri_foundation`. Clone the repository to that location:

```bash
git clone https://github.com/sharonchrista/agri-fm-water-stress.git ~/agri_foundation
cd ~/agri_foundation

conda env create -f environment.yml
conda activate agri-fm-env
# or: pip install -r requirements.txt
```

Requirements: Python 3.11, PyTorch 2.0, CUDA 12.4, an NVIDIA GPU (16 GB of memory or more recommended).

## Usage

```bash
python train_mlp_baseline.py                          # 1. SpectralMLP, saves checkpoints/groundnut_mlp_best.pt
python few_shot_eval.py                               # 2. Few-shot, saves logs/few_shot_results.json
CUDA_VISIBLE_DEVICES=0 python gp_uncertainty_head.py  # 3. GP head and calibration, logs/gp_results.json
python fix_wheat.py                                   # 4. Groundnut to wheat transfer
CUDA_VISIBLE_DEVICES=0 python prithvi_ms_finetune.py  # 5. Prithvi linear probe, logs/prithvi_eval.json
CUDA_VISIBLE_DEVICES=0 python cross_geo_eval_v2.py    # 6. Cross-geographic transfer
CUDA_VISIBLE_DEVICES=0 python train_rgb_v2.py         # 7. DensityNet, checkpoints/densitynet_best.pt
python generate_figures.py                            # 8. Figures 2-5
python generate_figures_6_7.py                        #    Figures 6-7
```

Approximate runtimes on a single NVIDIA Tesla T4 (16 GB): `train_mlp_baseline.py` 25 minutes, `few_shot_eval.py` 15 minutes, `gp_uncertainty_head.py` 45 minutes, `prithvi_ms_finetune.py` and `cross_geo_eval_v2.py` about 1 hour each, `train_rgb_v2.py` about 3 hours.

## License

Code is released under the MIT License (see `LICENSE`). HyperSL and Prithvi-EO-2.0 are subject to their own licenses; please refer to the original sources.

## Acknowledgements

The author thanks TIAND Hyderabad for the groundnut hyperspectral dataset, the University of Minnesota for the wheat HSI dataset, and the contributors of the Zenodo maize dataset for releasing real stress annotations.
