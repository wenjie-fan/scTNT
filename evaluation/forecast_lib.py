"""
The fate forecasts of scTNT, shared by the prediction notebooks, the mixture scripts and the attribution library:
    - `build_target_bins_per_cell`: the target bins of each cohort cell
    - `build_context_tier1`, `build_context_tier2`, `build_clone_context`: single-cell, with-history and clone contexts
    - `decode_latents`, `forecast_expression`: latents decoded to expression, and one forecast
    - `run_generation`, `run_clone_generation`: the forecasts of the cohort cells and of the evaluation clones
    - `collect_mog`: the mixing weights and component means of the forecasts from the single cell
    - `score_gen`, `agg_uniform`, `safe_corr`: the kNN fate of every forecast, its mean per cell or clone, and Pearson r
    - `W` is the length of the context window
"""
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from tqdm import tqdm

from fate_knn import score_cells


# ============================================================
# Target bins and contexts
# ============================================================

# Target bins of the cohort cells
def build_target_bins_per_cell(eval_df, split_bins, bin_col):
    """Per cell, the split's bins after its own bin, as `{cell index: bins}`."""
    all_bins = sorted(int(b) for b in np.unique(split_bins) if b >= 0)
    return {int(cidx): [b for b in all_bins if b > int(row[bin_col])] for cidx, row in eval_df.iterrows()}


# Single-cell context
def build_context_tier1(cell_idx, own_bin, W, device):
    """The single-cell context: the cell at the first position and padding copies of it (padded out)."""
    ctx_idx = torch.tensor([int(cell_idx)] * W, dtype=torch.long)
    ctx_pos = torch.tensor([int(own_bin)] * W, dtype=torch.long)
    ctx_mask = torch.zeros(W, dtype=torch.bool)
    ctx_mask[0] = True
    return (ctx_idx.unsqueeze(0).to(device), ctx_pos.unsqueeze(0).to(device), ctx_mask.unsqueeze(0).to(device))


# With-history context
def build_context_tier2(cell_idx, own_bin, clone_id, pred_index, W, device, rng):
    """
    The with-history context: clonemates drawn from earlier bins of the clone, then the cell at its own bin.

    Returns the context cell indices, their bins, the mask and the number of valid positions, the cell included.
    """
    bin2cells = pred_index.get(int(clone_id), {})
    pred_bins = sorted(b for b in bin2cells if b < own_bin)
    valid_idx = [int(rng.choice(bin2cells[b])) for b in pred_bins] + [int(cell_idx)]
    valid_pos = pred_bins + [int(own_bin)]
    if len(valid_idx) > W:
        valid_idx, valid_pos = valid_idx[-W:], valid_pos[-W:]
    vlen = len(valid_idx)
    pad = W - vlen
    ctx_idx = torch.tensor(valid_idx + [int(cell_idx)] * pad, dtype=torch.long)
    ctx_pos = torch.tensor(valid_pos + [int(own_bin)] * pad, dtype=torch.long)
    ctx_mask = torch.tensor([True] * vlen + [False] * pad, dtype=torch.bool)
    return (ctx_idx.unsqueeze(0).to(device), ctx_pos.unsqueeze(0).to(device), ctx_mask.unsqueeze(0).to(device), vlen)


# Clone context
def build_clone_context(bins_dict, context_cutoff, W, device, rng):
    """One cell drawn per context bin up to the cutoff, in a window of `W` positions (padded out)."""
    ctx_bins = sorted(b for b in bins_dict if b <= context_cutoff)[-W:]
    ctx_cells = [int(rng.choice(bins_dict[b])) for b in ctx_bins]
    valid_len = len(ctx_cells)
    ctx_idx = torch.tensor(ctx_cells, dtype=torch.long)
    ctx_pos = torch.tensor(ctx_bins, dtype=torch.long)
    ctx_mask = torch.ones(valid_len, dtype=torch.bool)
    pad_len = W - valid_len
    if pad_len > 0:
        ctx_idx = torch.cat([ctx_idx, ctx_idx[-1:].expand(pad_len)])
        ctx_pos = torch.cat([ctx_pos, ctx_pos[-1:].expand(pad_len)])
        ctx_mask = torch.cat([ctx_mask, torch.zeros(pad_len, dtype=torch.bool)])
    return ctx_idx.to(device), ctx_pos.to(device), ctx_mask.to(device)


# ============================================================
# Forecasts
# ============================================================

# Latents to expression
@torch.no_grad()
def decode_latents(model, lats, gen_data, device, bs=256):
    """Expression decoded from the latents by the geneGPT decoder, (N, G) without the <cls> column."""
    model.eval()
    tmpl = gen_data["gene_ids"][0:1].unsqueeze(0)
    out = []
    for i in range(0, len(lats), bs):
        b = torch.as_tensor(lats[i:i+bs], dtype=torch.float32, device=device).unsqueeze(1)
        N = b.shape[0]
        gids = tmpl.expand(N, 1, -1).contiguous()
        blab = torch.zeros(N, 1, dtype=torch.long, device=device)
        dec = model.scGPT_decode(b, gids, blab)
        out.append(dec["output"][:, 1:].cpu().numpy())
    return np.concatenate(out, axis=0)


# One forecast
@torch.no_grad()
def forecast_expression(model, gen_head, z_mask, gen_data, ctx_idx, ctx_pos, ctx_mask, target_pos, device):
    """The forecast of one context at one target bin: the mixture mean of the head, decoded to expression (1, G)."""
    gi = gen_data["gene_ids"][ctx_idx]
    vv = gen_data["values"][ctx_idx]
    bl = gen_data["batch_labels"][ctx_idx]
    go = model.forward_generation(gi, vv, bl, pos_ids=ctx_pos, target_pos=target_pos, z_mask=z_mask, pad_mask=ctx_mask)
    mog = gen_head(go["query_hid"], go["tau"])
    z_pred = (mog["pi"].unsqueeze(-1) * mog["mu"]).sum(dim=1)  # (1, D)
    return decode_latents(model, z_pred, gen_data, device)


# Forecasts of the cohort cells
@torch.no_grad()
def run_generation(model, gen_head, z_mask, eval_df, target_bins, gen_data, W, device, bin_col,
                   tier=1, pred_index=None, n_ctx_draws=1, seed=42, desc=""):
    """
    Forecast, for each cohort cell and each of its target bins, the cell's expression at that bin from the single-cell
        context (`tier=1`) or from `n_ctx_draws` with-history contexts (`tier=2`): the mixture mean, decoded.

    Returns `{cell index: {bin: (draws, G) expression}}` and, with history, `{cell index: clonemates in the context}`.
    """
    model.eval()
    gen_head.eval()
    out_expr, n_pred = {}, {}
    for cidx, row in tqdm(eval_df.iterrows(), total=len(eval_df), desc=desc):
        ci = int(cidx)
        own = int(row[bin_col])
        cl = int(row["clone_id"])
        tbins = target_bins.get(ci, [])
        if not tbins:
            continue
        out_expr[ci] = {}
        for tb in tbins:
            tpos = torch.tensor([int(tb)], dtype=torch.long, device=device)
            draws = []
            for d in range(n_ctx_draws if tier == 2 else 1):
                if tier == 1:
                    cidx_t, cpos, cmask = build_context_tier1(ci, own, W, device)
                else:
                    rng = np.random.default_rng(seed + ci * 100 + d)
                    cidx_t, cpos, cmask, vlen = build_context_tier2(ci, own, cl, pred_index, W, device, rng)
                    if d == 0:
                        n_pred[ci] = max(0, vlen - 1)
                draws.append(forecast_expression(model, gen_head, z_mask, gen_data, cidx_t, cpos, cmask, tpos, device))
            out_expr[ci][int(tb)] = np.concatenate(draws, 0)
    return out_expr, n_pred


# Forecasts of the evaluation clones
@torch.no_grad()
def run_clone_generation(model, gen_head, z_mask, eval_clones, gen_data, context_cutoff, W, target_bins, n_ctx_draws,
                         device, desc=""):
    """
    Forecast, for each evaluation clone and each target bin, the clone's expression at that bin from `n_ctx_draws`
        contexts of one cell per context bin: the mixture mean, decoded.

    Returns `{clone: {bin: (n_ctx_draws, G) expression}}`.
    """
    model.eval()
    gen_head.eval()
    out_expr = {}
    for clone_id, bins_dict in tqdm(eval_clones.items(), desc=desc):
        if not any(b <= context_cutoff for b in bins_dict):
            continue
        out_expr[clone_id] = {}
        for tb in target_bins:
            tpos = torch.tensor([tb], dtype=torch.long, device=device)
            draws = []
            for _ in range(n_ctx_draws):
                # The cells are drawn from the global generator of numpy, seeded by the caller
                ctx = build_clone_context(bins_dict, context_cutoff, W, device, np.random)
                cidx_t, cpos, cmask = (t.unsqueeze(0) for t in ctx)
                draws.append(forecast_expression(model, gen_head, z_mask, gen_data, cidx_t, cpos, cmask, tpos, device))
            out_expr[clone_id][tb] = np.concatenate(draws, 0)
    return out_expr


# Mixture components of the forecasts from the single cell
@torch.no_grad()
def collect_mog(model, gen_head, z_mask, eval_df, target_bins, gen_data, W, device, bin_col):
    """Per cohort cell and target bin, the mixing weights and component means of the single-cell forecast."""
    model.eval()
    gen_head.eval()
    rows = []
    for cell_idx, row in eval_df.iterrows():
        ci = int(cell_idx)
        tgt = target_bins.get(ci, [])
        if not tgt:
            continue
        ctx_idx, ctx_pos, ctx_mask = build_context_tier1(ci, int(row[bin_col]), W, device)
        gi = gen_data["gene_ids"][ctx_idx]
        vv = gen_data["values"][ctx_idx]
        bl = gen_data["batch_labels"][ctx_idx]
        for tb in tgt:
            tp = torch.tensor([int(tb)], dtype=torch.long, device=device)
            go = model.forward_generation(gi, vv, bl, pos_ids=ctx_pos, target_pos=tp, z_mask=z_mask, pad_mask=ctx_mask)
            mog = gen_head(go["query_hid"], go["tau"])
            pi = mog["pi"][0].cpu().numpy()  # (K,)
            mu = mog["mu"][0].cpu().numpy()  # (K, D)
            rows.append(dict(
                cell_idx=ci, target_bin=int(tb),
                pi_0=float(pi[0]), pi_1=float(pi[1]), mu_0=mu[0], mu_1=mu[1]
            ))
    return pd.DataFrame(rows)


# ============================================================
# Fate readout
# ============================================================

# kNN fate of every forecast
def score_gen(clf, gen_dict, target_class):
    """Score the forecasts `{key: {bin: (n, G)}}` in one kNN call; returns `{key: {bin: (n,) P(target_class)}}`."""
    out = {ci: {} for ci in gen_dict}
    arrs, keys = [], []
    for ci, by_bin in gen_dict.items():
        for b, a in by_bin.items():
            if a.shape[0] == 0:
                out[ci][b] = np.zeros((0,))
                continue
            arrs.append(a)
            keys.append((ci, b, a.shape[0]))
    if not arrs:
        return out
    sc = score_cells(clf, np.concatenate(arrs, 0), target_class=target_class)
    off = 0
    for ci, b, n in keys:
        out[ci][b] = sc[off:off + n]
        off += n
    return out


# Mean fate per cell or clone
def agg_uniform(scored):
    """Per cell or clone, the mean fate over all its forecasts, every draw and bin weighted equally, as a Series."""
    out = {}
    for key, by_bin in scored.items():
        arrs = [p for p in by_bin.values() if p.shape[0] > 0]
        out[int(key)] = float(np.concatenate(arrs).mean()) if arrs else np.nan
    return pd.Series(out, dtype=float)


# Pearson correlation
def safe_corr(a, b):
    """Pearson r and its p-value over the pairs with both values finite; NaN with fewer than three pairs."""
    a, b = np.asarray(a), np.asarray(b)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return np.nan, np.nan
    return pearsonr(a[m], b[m])
