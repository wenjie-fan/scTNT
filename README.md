# scTNT

Code of the paper "scTNT: self-supervised forecasting of single-cell state sequences for clonal fate prediction" by
Wenjie Fan, Antonio Orvieto and Manfred Claassen.

## Installation

Linux x86-64 with an NVIDIA GPU and a C++ compiler, tested on Ubuntu 20.04 with an NVIDIA RTX A6000. The environment
built in two to three minutes. In the repository folder:

```bash
conda env create -f environment.yml
conda activate sctnt
pip install --no-deps scgpt==0.2.2
SITE=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
patch -N -r - -p1 -d "$SITE" < envs/patches/scgpt-0.2.2.patch
patch -N -r - -p1 -d "$SITE" < envs/patches/wot-1.0.8.post2.patch
```

## Data

Under `data_scTNT/` beside the repository folder (or the path in `SCTNT_DATA`):

- LARRY (Weinreb et al. 2020): the six `stateFate_inVitro_*` files that the authors list in the paper's folder of
  https://github.com/AllonKleinLab/paper-data, decompressed into `weinreb/vitro/`.
- CellTag (Biddy et al. 2018): `Biddy_2018_Nature.h5ad` from scLTdb (https://doi.org/10.5281/zenodo.12176634), saved
  as `biddy/Biddy_2018_Nature_scLTdb.h5ad`, and the three `GSE99915_reprogramming.timecourse.dge_*` files from
  https://ftp.ncbi.nlm.nih.gov/geo/series/GSE99nnn/GSE99915/suppl/ in `biddy/geo_GSE99915/`.

The gene panels use CollecTRI, which decoupler downloads on first use; the code saves it in `resources/`.

## Pipeline

1. `preprocess/`: `weinreb_preprocess.ipynb`; `biddy_cell_barcodes.py`, then `biddy_preprocess.ipynb`
2. `pretrain/`: geneGPT pretraining, one notebook per dataset
3. `train/`: cellGPT training, one notebook per task
4. `evaluation/`: fate prediction and attribution

The preprocessing notebooks keep their save lines commented out, and `weinreb_preprocess.ipynb` also the cells that
build `weinreb_scpd.h5ad` from the raw files; uncomment them for a first run.

Without a Weights & Biases account, set `WANDB_MODE=disabled`.

Checkpoints go under `save_scTNT_pretrain/` and `save_scTNT_generation/` beside the repository folder.
`sctnt_paths.py` lists these folders and the environment variable that moves each.

## Demo

With `BIDDY_SMOKE=3` set, `pretrain/biddy_scTNT_pretrain.ipynb` and `train/biddy_scTNT_generation.ipynb` run three
epochs on the preprocessed CellTag data, in about 3 min and 1 min on one NVIDIA RTX A6000. Set `geneGPT_ckpt_path`
in the second to the `scTNT_final_model.pt` that the first saves.

## Licence

MIT, see `LICENSE`. Code adapted from other projects is credited in `THIRD_PARTY_NOTICES.md`.
