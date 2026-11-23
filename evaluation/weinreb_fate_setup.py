"""
Shared setup of the LARRY fate tasks:
    data, tokenization, the trained scTNT with its mixture-of-Gaussians head,
    the clone bin index, the clonal ground truth, the evaluation cohort and the kNN reference

`setup_all(task)` returns all of it as one namespace:
    - `task='mo'` is the within-monocyte task (Neu-like against DC-like)
    - `task='sectionB'` is the two-branch fate task (monocyte against neutrophil)
"""
import os, sys, warnings
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import scanpy as sc
import torch
from tqdm import tqdm

_HERE = Path(__file__).resolve().parent
MODEL_DIR = _HERE.parent / 'model'
for _dir in (MODEL_DIR, _HERE.parent / 'preprocess', _HERE.parent):
    if str(_dir) not in sys.path:
        sys.path.append(str(_dir))

from scgpt.tokenizer import tokenize_and_pad_batch
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scTNT_model import scTNT
from generation_head import MoGGenerationHead, compute_z_mask
from scTNT_config import Config, seed_everything
from fate_knn import build_knn_classifier
from preprocess import build_clone_bin_index
from sctnt_paths import DATA, TRAIN_CKPTS
warnings.filterwarnings('ignore', category=FutureWarning)

SCTNT_DATA_PATH = f'{DATA}/weinreb/vitro/processed/'
CONTEXT_CUTOFF = 8
GEN_CONTEXT_SIZE = int(os.environ.get('SCTNT_CONTEXT_SIZE', 9))
MIN_LABELLED_PER_CLONE = 3
SEED = 42
FATE_DAYS = (4, 6)
EVAL_DAYS = (2,)  # the days of the cohort cells

# Per task: the cache folder, checkpoint, pseudotime bins, eligible clones, the two classes and their label column
TASKS = {
    'mo': dict(
        training_mode='mo_only',
        ckpt=f'{TRAIN_CKPTS}/dev_weinreb_mo_seed42/generation_best_loss_model.pt',
        pt_col='pt_qbin_mo', seq_key='seq_clones_mo',
        classes=('Neu-like', 'DC-like'), label_col='mo_like_class'),
    'sectionB': dict(
        training_mode='dual_branch_sectionB',
        ckpt=f'{TRAIN_CKPTS}/dev_weinreb_neumo_seed42/generation_best_loss_model.pt',
        pt_col='pt_qbin_dual', seq_key=None,
        classes=('Monocyte', 'Neutrophil'), label_col='cell_type'),
}


# ============================================================
# Data and tokenization
# ============================================================

# Cache folder of a task
def cache_dir(task):
    return _HERE / 'cache' / TASKS[task]['training_mode']


# Binned split
def load_data(split='test'):
    """Read a LARRY binned split."""
    adata = sc.read_h5ad(os.path.join(SCTNT_DATA_PATH, f'weinreb_NM_tfpanel_{split}_binned.h5ad'))
    return adata


# Config, vocabulary and panel
def build_config(adata, device):
    """Config for the evaluation pipeline, the gene vocabulary and the panel's token ids."""
    config = Config()
    config.dataset_name = 'weinreb'
    config.gen_context_size = GEN_CONTEXT_SIZE
    config.cyto_block_size = GEN_CONTEXT_SIZE + 1
    config.gen_n_components = 2
    config.gen_hidden_dim = 256
    assert np.all(adata.obs['batch_id'] == 0)
    config.num_batch_types = 1
    config.device = device
    vocab = GeneVocab.from_file(MODEL_DIR / 'vocab.json')
    vocab.set_default_index(vocab['<pad>'])
    config.ntoken = len(vocab)
    gene_ids = np.array(vocab(adata.var['gene_name'].values.tolist()))
    assert np.all(gene_ids != vocab['<pad>']), 'a panel gene is not in the vocabulary'
    config.n_hvg = len(gene_ids)
    config.input_emb_style = 'continuous'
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
                'batch_labels': torch.from_numpy(np.asarray(adata.obs['batch_id'])).long().to(device)}
    return gen_data, tok['genes'][0].to(device), torch.tensor(0, device=device)


# ============================================================
# Model and geneGPT passes
# ============================================================

# scTNT and its head
def load_model_and_head(config, vocab, gene_ids_single, batch_label_single, ckpt, device):
    """scTNT and its mixture-of-Gaussians head loaded from a generation checkpoint, in eval mode."""
    model = scTNT(config, vocab, zero_init_residual=True, backbone='gpt').to(device)
    ck = torch.load(ckpt, map_location=device)
    model.load_state_dict(ck['model_state_dict'])
    z_mask_init = compute_z_mask(model, gene_ids_single, batch_label_single, mask_value=config.mask_value)
    gen_head = MoGGenerationHead(d_model=config.cyto_n_embd, n_components=config.gen_n_components,
                                 hidden_dim=config.gen_hidden_dim, sigma_decay=config.gen_sigma_decay,
                                 z_mask_init=z_mask_init, trainable_z_mask=False).to(device)
    gen_head.load_state_dict(ck['gen_head_state_dict'], strict=False)
    model.eval()
    gen_head.eval()
    return model, gen_head, gen_head.z_mask, ck.get('epoch', '?')


# Reconstruction by the autoencoder geneGPT
@torch.no_grad()
def compute_geneGPT_ae_recon_subset(model, gen_data, cell_idx, device, batch_size=64):
    """Expression of the cells reconstructed by the autoencoder geneGPT, (N, G) without the <cls> column."""
    model.eval()
    gids_dec_template = gen_data['gene_ids'][0:1].unsqueeze(0)
    out = []
    for i in tqdm(range(0, len(cell_idx), batch_size), desc='geneGPT AE recon'):
        bi = cell_idx[i:i + batch_size]
        b = len(bi)
        gids = gen_data['gene_ids'][bi].unsqueeze(1)
        vals = gen_data['values'][bi].unsqueeze(1)
        blab = gen_data['batch_labels'][bi].unsqueeze(1)
        enc = model.scGPT_encode(gids, vals, blab)
        latent = enc['latent_emb'].reshape(b, 1, -1)
        gids_dec = gids_dec_template.expand(b, 1, -1).contiguous()
        blab_dec = torch.zeros(b, 1, dtype=torch.long, device=device)
        dec = model.scGPT_decode(latent, gids_dec, blab_dec)
        out.append(dec['output'].reshape(b, 1, -1)[:, 0, 1:].cpu().numpy())
    return np.concatenate(out, axis=0)


# geneGPT latents
@torch.no_grad()
def compute_geneGPT_latents_subset(model, gen_data, cell_idx, device, batch_size=64):
    """geneGPT latents of the cells, (N, D)."""
    model.eval()
    out = []
    for i in tqdm(range(0, len(cell_idx), batch_size), desc='geneGPT encode'):
        bi = cell_idx[i:i + batch_size]
        b = len(bi)
        gids = gen_data['gene_ids'][bi].unsqueeze(1)
        vals = gen_data['values'][bi].unsqueeze(1)
        blab = gen_data['batch_labels'][bi].unsqueeze(1)
        enc = model.scGPT_encode(gids, vals, blab)
        out.append(enc['latent_emb'].reshape(b, -1).cpu().numpy())
    return np.concatenate(out, axis=0)


# ============================================================
# Clonal ground truth and evaluation cohort
# ============================================================

# Evaluation clones of the within-monocyte task
def filter_fate_clones(cbi, adata, context_cutoff=CONTEXT_CUTOFF, min_mono_labelled=MIN_LABELLED_PER_CLONE,
                       clone_col='clone_id', label_col='mo_like_class'):
    """
    The clones with a context bin (up to `context_cutoff`), a target bin (after it)
        and at least `min_mono_labelled` monocyte-labelled cells.

    Returns their clone bin index and the kept clone ids.
    """
    labels = adata.obs[label_col].astype(str).values
    clones = adata.obs[clone_col].values.astype(int)
    is_mono = (labels == 'Neu-like') | (labels == 'DC-like')
    mono_counts = pd.Series(clones[is_mono]).value_counts()
    out, kept = {}, []
    for cid in cbi:
        ctx = [b for b in cbi[cid] if b <= context_cutoff]
        tgt = [b for b in cbi[cid] if b > context_cutoff]
        if ctx and tgt and int(mono_counts.get(cid, 0)) >= min_mono_labelled:
            out[cid] = cbi[cid]
            kept.append(cid)
    return out, kept


# Within-monocyte ground truth
def compute_gt_within_mono(adata, clone_ids, label_col='mo_like_class', clone_col='clone_id'):
    """Compute per clone, the Neu-like and DC-like counts and the within-monocyte Neu-like fraction `gt_neu_frac`."""
    df = pd.DataFrame({'clone': adata.obs[clone_col].values.astype(int),
                       'label': adata.obs[label_col].astype(str).values})
    rows = []
    for cid in clone_ids:
        sub = df[(df['clone'] == cid) & df['label'].isin(['Neu-like', 'DC-like'])]
        n_nl = int((sub['label'] == 'Neu-like').sum())
        n_dc = int((sub['label'] == 'DC-like').sum())
        n_mo = n_nl + n_dc
        rows.append(dict(clone_id=int(cid), n_neu_like=n_nl, n_dc_like=n_dc,
                         gt_neu_frac=(n_nl / n_mo) if n_mo else np.nan))
    return pd.DataFrame(rows).set_index('clone_id')


# Clonal neutrophil probability
def compute_clone_p_neu(adata, clone_col='clone_id', day_col='day', celltype_col='cell_type',
                        neu_label='Neutrophil', mo_label='Monocyte', fate_days=FATE_DAYS, min_fate_cells=1):
    """Compute per clone, the neutrophil and monocyte counts on the fate days and the clonal neutrophil probability `p_neu`."""
    obs = adata.obs[[clone_col, day_col, celltype_col]].copy()
    obs[day_col] = pd.to_numeric(obs[day_col], errors='coerce')
    obs = obs[obs[clone_col].astype(int) >= 0]
    obs = obs[obs[day_col].isin(list(fate_days)) & obs[celltype_col].isin([neu_label, mo_label])]
    if obs.empty:
        return pd.DataFrame(columns=['n_neu', 'n_mo', 'n_fate', 'p_neu'])
    ct = obs.groupby([clone_col, celltype_col]).size().unstack(fill_value=0)
    n_neu = ct[neu_label] if neu_label in ct.columns else pd.Series(0, index=ct.index)
    n_mo = ct[mo_label] if mo_label in ct.columns else pd.Series(0, index=ct.index)
    out = pd.DataFrame({'n_neu': n_neu.astype(int), 'n_mo': n_mo.astype(int), 'n_fate': (n_neu + n_mo).astype(int)})
    out = out[out['n_fate'] >= int(min_fate_cells)].copy()
    out['p_neu'] = out['n_neu'] / out['n_fate']
    out.index = out.index.astype(int)
    return out.sort_index()


# Evaluation cohort of the two-branch task
def build_eval_cohort(adata, clone_p_df, eval_days=EVAL_DAYS):
    """
    The evaluation cohort: the cells collected on `eval_days` with a pseudotime bin
        whose clone has a clonal neutrophil probability `gt_p_neu`.
    """
    day_arr = pd.to_numeric(adata.obs['day'], errors='coerce').values
    ptbin_arr = adata.obs['pt_qbin_dual'].values.astype(int)
    clone_arr = adata.obs['clone_id'].values.astype(int)
    in_mo_arr = adata.obs['in_mo_trajectory'].astype(bool).values
    in_neu_arr = adata.obs['in_neu_trajectory'].astype(bool).values
    celltype_arr = adata.obs['cell_type'].astype(str).values

    valid_clone_set = set(int(c) for c in clone_p_df.index)

    eval_mask = (
        np.isin(day_arr, list(eval_days)) &
        (ptbin_arr >= 0) &
        pd.Series(clone_arr).isin(valid_clone_set).values
    )
    eval_cell_idx = np.where(eval_mask)[0]

    eval_cells_df = pd.DataFrame({
        'cell_idx': eval_cell_idx,
        'clone_id': clone_arr[eval_cell_idx],
        'day': day_arr[eval_cell_idx],
        'pt_qbin_dual': ptbin_arr[eval_cell_idx],
        'cell_type': celltype_arr[eval_cell_idx],
        'in_mo_trajectory': in_mo_arr[eval_cell_idx],
        'in_neu_trajectory': in_neu_arr[eval_cell_idx],
    }).set_index('cell_idx')
    eval_cells_df['gt_p_neu'] = eval_cells_df['clone_id'].map(clone_p_df['p_neu']).astype(float)
    return eval_cells_df


# ============================================================
# Attribution weights
# ============================================================

# Clone bin weights
def build_clone_bin_weights(adata, clone_ids, target_bins, mono_classes=('Neu-like', 'DC-like'),
                            clone_col='clone_id', label_col='mo_like_class', pt_col='pt_qbin_mo'):
    """
    Compute per clone, the share of its monocyte-labelled cells in each target bin,
        the weight of the clone's forecasts into that bin in the attribution.
    """
    target_set = set(int(b) for b in target_bins)
    labels = adata.obs[label_col].astype(str).values
    clones = adata.obs[clone_col].values.astype(int)
    bins = adata.obs[pt_col].values.astype(int)
    mono = np.isin(labels, list(mono_classes))
    out = {}
    for cid in clone_ids:
        bs = bins[(clones == int(cid)) & mono]
        bs = bs[np.isin(bs, list(target_set))]
        if bs.size == 0:
            out[int(cid)] = {}
            continue
        vc = pd.Series(bs).value_counts(normalize=True)
        out[int(cid)] = {int(b): float(w) for b, w in vc.items()}
    return out


# ============================================================
# Setup
# ============================================================

# The setup as one namespace
def setup_all(task='mo', split='test', device=None, ckpt=None, fit_knn=True):
    """
    Data, config, model and head of one task, with its clonal ground truth and evaluation cells.
        - `task='mo'`: the clone bin index, the evaluation clones and their within-monocyte ground truth `gt_df`.
        - `task='sectionB'`: the clonal neutrophil probability `clone_p_df` and the evaluation cohort `eval_cells_df`.
    `ckpt` defaults to the task's checkpoint.
    With `fit_knn`, the kNN reference `clf_gene` on the task's two classes in the training split,
        on their expression reconstructed by geneGPT.
    """
    assert task in TASKS
    cfg = TASKS[task]
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if ckpt is None:
        ckpt = cfg['ckpt']
    seed_everything(SEED)
    adata = load_data(split)
    config, vocab, gene_ids, max_len = build_config(adata, device)
    gen_data, gids1, blab1 = tokenize_eval(adata, gene_ids, vocab, config, max_len, device)
    model, gen_head, z_mask, epoch = load_model_and_head(config, vocab, gids1, blab1, ckpt, device)
    ns = SimpleNamespace(task=task, device=device, ckpt=ckpt, epoch=epoch, cache_dir=cache_dir(task),
                         adata=adata, config=config, vocab=vocab, gene_ids=gene_ids, max_len=max_len,
                         gen_data=gen_data, gene_ids_single=gids1, batch_label_single=blab1,
                         model=model, gen_head=gen_head, z_mask=z_mask, classes=cfg['classes'])

    # Clonal ground truth and the evaluation cells
    if task == 'mo':
        cbi = build_clone_bin_index(adata, adata.uns[cfg['seq_key']], pt_bin_col=cfg['pt_col'])
        eval_clones, fate_eval_ids = filter_fate_clones(cbi, adata)
        ns.cbi = cbi
        ns.eval_clones = eval_clones
        ns.fate_eval_ids = fate_eval_ids
        ns.gt_df = compute_gt_within_mono(adata, fate_eval_ids)
        eval_clone_ids = set(int(c) for c in fate_eval_ids)
    else:
        ns.clone_p_df = compute_clone_p_neu(adata)
        ns.eval_cells_df = build_eval_cohort(adata, ns.clone_p_df)
        eval_clone_ids = set(int(c) for c in ns.eval_cells_df['clone_id'])
    if fit_knn:
        # Reference: the task's two classes in the training split
        adata_tr = load_data('train')
        assert list(adata_tr.var_names) == list(adata.var_names), \
            'the training and test splits must share the gene panel'
        assert np.all(adata_tr.obs['batch_id'] == 0)
        gd_tr, _, _ = tokenize_eval(adata_tr, gene_ids, vocab, config, max_len, device)
        lab = adata_tr.obs[cfg['label_col']].astype(str).values
        ref_idx = np.where(np.isin(lab, list(cfg['classes'])))[0]
        tr_clones = set(adata_tr.obs['clone_id'].values[ref_idx].astype(int))
        assert not (tr_clones & eval_clone_ids), 'the reference clones overlap the evaluation clones'
        ns.ref_labels = lab[ref_idx]
        ref_expr = compute_geneGPT_ae_recon_subset(model, gd_tr, ref_idx, device)
        ns.clf_gene = build_knn_classifier(ref_expr, ns.ref_labels)
    return ns
