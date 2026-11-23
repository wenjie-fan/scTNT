"""
Setup of the CellTag fate task:
    the clonal ground truth and the evaluation cohort, the clone bin index,
    the trained scTNT with its mixture-of-Gaussians head and the kNN reference

`setup_all()` returns all of it as one namespace; the baselines import the ground truth and the cohort without it.
"""
import os, sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import scanpy as sc
import torch

_HERE = Path(__file__).resolve().parent
_MODEL_DIR = _HERE.parent / 'model'
for _dir in (_MODEL_DIR, _HERE.parent / 'preprocess', _HERE.parent):
    if str(_dir) not in sys.path:
        sys.path.append(str(_dir))

from scgpt.tokenizer import tokenize_and_pad_batch
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scTNT_model import scTNT
from scTNT_config import Config, seed_everything
from generation_head import MoGGenerationHead, compute_z_mask
from fate_knn import build_knn_classifier
from preprocess import build_clone_bin_index
from weinreb_fate_setup import compute_geneGPT_ae_recon_subset, compute_geneGPT_latents_subset
from sctnt_paths import DATA, TRAIN_CKPTS

SCTNT_DATA_PATH = f'{DATA}/biddy/processed/'
REPROG_LABEL = 'Reprogrammed'
FAILED_LABEL = 'Failed'
OTHERS_LABEL = 'Others'
BRANCH_CLASSES = (REPROG_LABEL, FAILED_LABEL)
TARGET_CLASS = REPROG_LABEL
CONTEXT_CUTOFF = 8
EVAL_DAY_MAX = 12
MISSING_BARCODE = -2147483648  # an undetected barcode in the release
GEN_CKPT = f'{TRAIN_CKPTS}/dev_biddy_seed42/generation_best_loss_model.pt'
GEN_CONTEXT_SIZE = 4
SEED = 42


# ============================================================
# Data and tokenization
# ============================================================

# Binned split
def load_data(split='test'):
    """Read a CellTag binned split and add the single-batch column `batch_id`."""
    ad = sc.read_h5ad(os.path.join(SCTNT_DATA_PATH, f'biddy_tfpanel_{split}_binned.h5ad'))
    ad.obs['batch_id'] = 0
    return ad


# Config, vocabulary and panel
def build_config(adata, device):
    """Config for the evaluation pipeline, the gene vocabulary and the panel's token ids; the gene symbols are upper-cased to match the vocabulary."""
    config = Config()
    config.dataset_name = 'biddy'
    config.device = device
    config.gen_context_size = GEN_CONTEXT_SIZE
    config.cyto_block_size = GEN_CONTEXT_SIZE + 1
    config.gen_n_components = 2
    config.gen_hidden_dim = 256
    config.num_batch_types = 1
    config.input_emb_style = 'continuous'
    vocab = GeneVocab.from_file(_MODEL_DIR / 'vocab.json')
    vocab.set_default_index(vocab['<pad>'])
    config.ntoken = len(vocab)
    gene_ids = np.array(vocab(adata.var['gene_name'].astype(str).str.upper().tolist()))
    assert np.all(gene_ids != vocab['<pad>']), 'a panel gene is not in the vocabulary'
    config.n_hvg = len(gene_ids)
    return config, vocab, gene_ids, config.n_hvg + 1


# Tokenization
def tokenize_eval(adata, gene_ids, vocab, config, max_len, device):
    """
    Tokenize for evaluation the binned expression of every cell.

    Returns the model inputs (`gene_ids`, `values`, `batch_labels`) on `device`, then
        the gene ids of one cell and a zero batch label, the two inputs of `compute_z_mask`.
    """
    tok = tokenize_and_pad_batch(np.asarray(adata.layers['X_binned']), gene_ids, max_len=max_len,
                                 vocab=vocab, pad_token=config.pad_token, pad_value=config.pad_value,
                                 append_cls=True, include_zero_gene=True)
    gen_data = {'gene_ids': tok['genes'].to(device), 'values': tok['values'].to(device),
                'batch_labels': torch.zeros(adata.n_obs, dtype=torch.long, device=device)}
    return gen_data, tok['genes'][0].to(device), torch.tensor(0, device=device)


# ============================================================
# Model
# ============================================================

# scTNT and its head
def load_model_and_head(config, vocab, gids1, blab1, ckpt, device):
    """scTNT and its mixture-of-Gaussians head loaded from a generation checkpoint, in eval mode."""
    model = scTNT(config, vocab, zero_init_residual=True, backbone='gpt').to(device)
    ck = torch.load(ckpt, map_location=device)
    model.load_state_dict(ck['model_state_dict'])
    z_mask_init = compute_z_mask(model, gids1, blab1, mask_value=config.mask_value)
    gen_head = MoGGenerationHead(d_model=config.cyto_n_embd, n_components=config.gen_n_components,
                                 hidden_dim=config.gen_hidden_dim, sigma_decay=config.gen_sigma_decay,
                                 z_mask_init=z_mask_init, trainable_z_mask=False).to(device)
    gen_head.load_state_dict(ck['gen_head_state_dict'], strict=False)
    model.eval()
    gen_head.eval()
    return model, gen_head, gen_head.z_mask, ck.get('epoch', '?')


# ============================================================
# Clonal ground truth and evaluation cohort
# ============================================================

# Clonal reprogrammed probability
def compute_clone_p_reprog(adata, clone_col='clone_id', celltype_col='celltype',
                           reprog_label=REPROG_LABEL, failed_label=FAILED_LABEL, min_fate_cells=1):
    """Compute per clone, the reprogrammed and dead-end counts over its committed cells and the clonal reprogrammed probability `p_reprog`."""
    obs = adata.obs[[clone_col, celltype_col]].copy()
    obs = obs[obs[clone_col].astype(int) >= 0]
    obs = obs[obs[celltype_col].isin([reprog_label, failed_label])]
    if obs.empty:
        return pd.DataFrame(columns=['n_reprog', 'n_failed', 'n_fate', 'p_reprog'])
    ct = obs.groupby([clone_col, celltype_col]).size().unstack(fill_value=0)
    n_r = ct[reprog_label] if reprog_label in ct.columns else pd.Series(0, index=ct.index)
    n_f = ct[failed_label] if failed_label in ct.columns else pd.Series(0, index=ct.index)
    out = pd.DataFrame({'n_reprog': n_r.astype(int), 'n_failed': n_f.astype(int),
                        'n_fate': (n_r + n_f).astype(int)})
    out = out[out['n_fate'] >= int(min_fate_cells)].copy()
    out['p_reprog'] = out['n_reprog'] / out['n_fate']
    out.index = out.index.astype(int)
    return out.sort_index()


# Evaluation cohort
def build_eval_cohort(
        adata, clone_p_df, eval_day_max=EVAL_DAY_MAX,
        clone_col='clone_id', celltype_col='celltype', day_col='day_num',
        others_label=OTHERS_LABEL, pt_bin_col='pt_qbin'
    ):
    """
    The evaluation cohort: the uncommitted cells collected up to day `eval_day_max`
        whose clone has a clonal reprogrammed probability.
    """
    obs = adata.obs
    day = pd.to_numeric(obs[day_col], errors='coerce').to_numpy()
    ct = obs[celltype_col].astype(str).to_numpy()
    clones = obs[clone_col].astype(int).to_numpy()
    gt_map = clone_p_df['p_reprog'].to_dict()
    has_gt = np.array([c in gt_map for c in clones])
    mask = (ct == others_label) & (day <= eval_day_max) & has_gt
    idx = np.where(mask)[0]
    # A cell without a day-0 and a day-3 barcode has no clone in the release, so it must not be scored
    no_clone = (obs['barcode_day0'].to_numpy() == MISSING_BARCODE) & (obs['barcode_day3'].to_numpy() == MISSING_BARCODE)
    assert not no_clone[idx].any(), 'a cell without a day-0 and a day-3 barcode is in the evaluation cohort'
    df = pd.DataFrame({
        'clone_id': clones[idx],
        'day_num': day[idx].astype(int),
        'pt_qbin': obs[pt_bin_col].to_numpy()[idx].astype(int),
        'gt_p_reprog': np.array([gt_map[c] for c in clones[idx]], dtype=float),
    }, index=idx)
    return df


# Cohort flags of the test split
def add_cell_clonal_p_reprog(
        adata, clone_p_df, eval_day_max=EVAL_DAY_MAX,
        clone_col='clone_id', celltype_col='celltype', day_col='day_num',
        key_added='clonal_p_reprog', fill_value=np.nan
    ):
    """
    Write each evaluation cell's clonal reprogrammed probability to `obs[key_added]`
        and the cohort mask to `obs['in_eval_cohort']`.
    """
    eval_df = build_eval_cohort(adata, clone_p_df, eval_day_max=eval_day_max, clone_col=clone_col,
                                celltype_col=celltype_col, day_col=day_col)
    p = np.full(adata.n_obs, fill_value, dtype=float)
    in_eval = np.zeros(adata.n_obs, dtype=bool)
    p[eval_df.index.to_numpy()] = eval_df['gt_p_reprog'].to_numpy()
    in_eval[eval_df.index.to_numpy()] = True
    adata.obs[key_added] = p
    adata.obs['in_eval_cohort'] = in_eval
    return in_eval


# ============================================================
# Attribution weights
# ============================================================

# Clone bin weights
def build_clone_fate_bin_weights(adata, clone_ids, clone_col='clone_id', celltype_col='celltype',
                                 pt_col='pt_qbin', branch_classes=BRANCH_CLASSES):
    """
    Compute per clone, the share of its committed cells in each pseudotime bin,
        the weight of the clone's forecasts into that bin in the attribution.
    """
    clones = adata.obs[clone_col].values.astype(int)
    bins = adata.obs[pt_col].values.astype(int)
    ct = adata.obs[celltype_col].astype(str).values
    valid = np.isin(ct, list(branch_classes)) & (bins >= 0)
    out = {}
    for cid in {int(c) for c in clone_ids}:
        m = valid & (clones == cid)
        if not m.any():
            out[cid] = {}
            continue
        vc = pd.Series(bins[m]).value_counts(normalize=True)
        out[cid] = {int(b): float(w) for b, w in vc.items()}
    return out


# ============================================================
# Setup
# ============================================================

# The setup as one namespace
def setup_all(split='test', device=None, ckpt=GEN_CKPT, eval_day_max=EVAL_DAY_MAX, fit_knn=True):
    """
    Data, config, model and head, with the clonal ground truth, the evaluation cohort and its clone bin weights.

    With `fit_knn`, the kNN reference `clf_gene` on the committed cells of the training split,
        on their expression reconstructed by geneGPT.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seed_everything(SEED)
    adata = load_data(split)
    config, vocab, gene_ids, max_len = build_config(adata, device)
    gen_data, gids1, blab1 = tokenize_eval(adata, gene_ids, vocab, config, max_len, device)
    model, gen_head, z_mask, epoch = load_model_and_head(config, vocab, gids1, blab1, ckpt, device)
    clone_p_df = compute_clone_p_reprog(adata)
    eval_df = build_eval_cohort(adata, clone_p_df, eval_day_max=eval_day_max)
    eval_df = eval_df[eval_df['pt_qbin'] >= 0].copy()
    cfbw = build_clone_fate_bin_weights(adata, eval_df['clone_id'].unique())
    ns = SimpleNamespace(split=split, device=device, ckpt=ckpt, epoch=epoch, adata=adata,
                         config=config, vocab=vocab, gene_ids=gene_ids, max_len=max_len,
                         gen_data=gen_data, gene_ids_single=gids1, batch_label_single=blab1,
                         model=model, gen_head=gen_head, z_mask=z_mask,
                         clone_p_df=clone_p_df, eval_cells_df=eval_df, clone_fate_bin_weights=cfbw,
                         classes=BRANCH_CLASSES, target_class=TARGET_CLASS)
    if fit_knn:
        # Reference: the committed cells of the training split
        adata_tr = load_data('train')
        assert list(adata_tr.var_names) == list(adata.var_names), 'the training and test splits must share the gene panel'
        gd_tr, _, _ = tokenize_eval(adata_tr, gene_ids, vocab, config, max_len, device)
        tr_ct = adata_tr.obs['celltype'].astype(str).values
        ref_idx = np.where(np.isin(tr_ct, list(BRANCH_CLASSES)))[0]
        ns.ref_labels = tr_ct[ref_idx]
        ns.clf_gene = build_knn_classifier(compute_geneGPT_ae_recon_subset(model, gd_tr, ref_idx, device), ns.ref_labels)
    return ns
