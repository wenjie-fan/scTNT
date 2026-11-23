"""
The folders outside the repository, each beside the repository folder or at the path in its environment variable:
    - `DATA`: the data, `data_scTNT/` or `SCTNT_DATA`
    - `PRETRAIN_CKPTS`: the checkpoints of `pretrain/`, `save_scTNT_pretrain/` or `SCTNT_PRETRAIN_CKPTS`
    - `TRAIN_CKPTS`: the checkpoints of `train/`, `save_scTNT_generation/` or `SCTNT_TRAIN_CKPTS`
    - `FIG_OUT`: the figures, `scTNT_paper/figures/` or `SCTNT_FIG_OUT`
    - `PBA_REPO`: the PBA authors' code, `PBA/` or `SCTNT_PBA_REPO`
    - `PRESCIENT_REPO`: the PRESCIENT authors' code, `prescient/` or `SCTNT_PRESCIENT_REPO`
    - `SCNODE_REPO`: the scNODE authors' code, `scNODE/` or `SCTNT_SCNODE_REPO`
    - `DEEPLINEAGE_REPO`: the Deep Lineage authors' code, `deep-lineage/` or `SCTNT_DEEPLINEAGE_REPO`
"""
import os
from pathlib import Path

BESIDE = Path(__file__).resolve().parent.parent  # parent folder of the repository

DATA = Path(os.environ.get("SCTNT_DATA", BESIDE / "data_scTNT"))
PRETRAIN_CKPTS = Path(os.environ.get("SCTNT_PRETRAIN_CKPTS", BESIDE / "save_scTNT_pretrain"))
TRAIN_CKPTS = Path(os.environ.get("SCTNT_TRAIN_CKPTS", BESIDE / "save_scTNT_generation"))
FIG_OUT = Path(os.environ.get("SCTNT_FIG_OUT", BESIDE / "scTNT_paper" / "figures"))
PBA_REPO = Path(os.environ.get("SCTNT_PBA_REPO", BESIDE / "PBA"))
PRESCIENT_REPO = Path(os.environ.get("SCTNT_PRESCIENT_REPO", BESIDE / "prescient"))
SCNODE_REPO = Path(os.environ.get("SCTNT_SCNODE_REPO", BESIDE / "scNODE"))
DEEPLINEAGE_REPO = Path(os.environ.get("SCTNT_DEEPLINEAGE_REPO", BESIDE / "deep-lineage"))
