"""
Integrated Gradients (IG) attribution of the fate forecast to the context genes, shared by the LARRY and CellTag
attribution notebooks and by the figure and paper-number notebooks that read their output:
    - The attribution target is the logit s = <z_pred, w_lat> + b_lat of a logistic regression on the geneGPT
      latents, fitted by the caller; z_pred is the forecast, the mixture mean of the head
    - Integrated gradients (Captum) of s with respect to the context expression, from a zero baseline in right
      Riemann steps, one row per clone, target bin and context draw, averaged over the history window
    - Row weights by forecast bin, clone-level means, one-sample t-tests over clones, and the volcano plot
"""
import hashlib

import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients
from scipy.stats import ttest_1samp

from forecast_lib import build_clone_context


# ============================================================
# Integrated gradients over the clone context
# ============================================================

# Seed of the context draws
def stable_seed(*parts):
    """A seed from `parts`, the same in every process."""
    key = "::".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") % (2 ** 31 - 1)


# Context tensors of the draws
def gather_context_tensors(gen_data, ctx_idx_per_draw):
    """The gene ids, values and batch labels of the context draws, stacked."""
    idx_stack = torch.stack(ctx_idx_per_draw, dim=0)
    return gen_data["gene_ids"][idx_stack], gen_data["values"][idx_stack], gen_data["batch_labels"][idx_stack]


# Baseline of the path integral
def make_ig_baseline(values_ctx):
    """The IG baseline: context values with every gene at zero, the <cls> value kept."""
    base = values_ctx.detach().to(torch.float32).clone()
    base[..., 1:] = 0.0
    return base


# Forward pass to the attribution target
def attribution_forward(scTNT_model, gen_head, w_lat, b_lat,
                        gene_ids_ctx, values_leaf, batch_labels_ctx,
                        pos_ids, target_pos, z_mask, pad_mask):
    """The logit s of a context, differentiable in the context values `values_leaf`."""
    enc = scTNT_model.scGPT_encode(gene_ids_ctx, values_leaf, batch_labels_ctx)
    B, W, _ = values_leaf.shape
    x_ctx = enc["latent_emb"].reshape(B, W, -1)
    gen_out = scTNT_model.forward_generation_from_latents(x_ctx, pos_ids, target_pos, z_mask, pad_mask=pad_mask)
    mog = gen_head(gen_out["query_hid"], gen_out["tau"])
    z_pred = (mog["pi"].unsqueeze(-1) * mog["mu"]).sum(dim=1)
    return (z_pred * w_lat).sum(dim=-1) + b_lat


# Integrated gradients of one batch of contexts
def integrated_gradients_batch(scTNT_model, gen_head, w_lat, b_lat, z_mask,
                               gene_ids_ctx, values_ctx, batch_labels_ctx,
                               pos_ids, target_pos, pad_mask, n_steps=16):
    """Integrated gradients of the logit s with respect to the context values, by Captum."""
    values_float = values_ctx.detach().to(torch.float32)
    baseline = make_ig_baseline(values_float)
    values_input = values_float.clone().requires_grad_(True)

    def _captum_fwd(values_leaf, gene_ids_ctx, batch_labels_ctx, pos_ids, target_pos, pad_mask):
        return attribution_forward(scTNT_model, gen_head, w_lat, b_lat,
                                   gene_ids_ctx, values_leaf, batch_labels_ctx,
                                   pos_ids, target_pos, z_mask, pad_mask)

    ig = IntegratedGradients(_captum_fwd, multiply_by_inputs=True)
    attrs, conv_delta = ig.attribute(
        inputs=values_input, baselines=baseline,
        additional_forward_args=(gene_ids_ctx, batch_labels_ctx, pos_ids, target_pos, pad_mask),
        n_steps=n_steps, method="riemann_right", internal_batch_size=int(values_float.shape[0]),
        return_convergence_delta=True)

    with torch.no_grad():
        s_last = attribution_forward(scTNT_model, gen_head, w_lat, b_lat,
                                     gene_ids_ctx, values_float, batch_labels_ctx,
                                     pos_ids, target_pos, z_mask, pad_mask)
    return attrs[..., 1:].detach(), s_last.detach(), conv_delta.detach()


# Average over the history positions
def slot_aggregate_ig(ig, pad_mask):
    """Aggregate attributions (draws, W, G) over the history positions that hold a cell."""
    pad = pad_mask.detach().to(torch.float32)
    denom = pad.sum(dim=1).clamp_min(1.0)
    return (pad[..., None] * ig).sum(dim=1) / denom[:, None]


# Attribution rows of one clone
def run_ig_for_clone(scTNT_model, gen_head, w_lat, b_lat, z_mask,
                     clone_id, bins_dict_for_ctx, target_bins_for_clone, gen_data,
                     context_cutoff, context_block_size, n_ctx_draws, device, rng, n_steps=16):
    """One row per target bin and context draw: the attribution, s and the convergence delta."""
    # The context draws of the clone
    ctx_list = [build_clone_context(bins_dict_for_ctx, context_cutoff, context_block_size, device, rng)
                for _ in range(n_ctx_draws)]
    gene_ids_ctx, values_ctx, batch_labels_ctx = gather_context_tensors(gen_data, [t[0] for t in ctx_list])
    pos_ids = torch.stack([t[1] for t in ctx_list], dim=0)
    pad_mask = torch.stack([t[2] for t in ctx_list], dim=0)

    # One batch per target bin
    rows = []
    for tgt_bin in target_bins_for_clone:
        target_pos = torch.full((n_ctx_draws,), tgt_bin, dtype=torch.long, device=device)
        ig, s, conv = integrated_gradients_batch(
            scTNT_model, gen_head, w_lat, b_lat, z_mask,
            gene_ids_ctx, values_ctx, batch_labels_ctx, pos_ids, target_pos, pad_mask, n_steps=n_steps)
        ig_TU = slot_aggregate_ig(ig, pad_mask)  # (n_ctx_draws, G)
        for d in range(n_ctx_draws):
            rows.append({"clone_id": int(clone_id), "target_bin": int(tgt_bin), "draw_idx": int(d),
                         "s": float(s[d].item()), "ig_TU": ig_TU[d].cpu().numpy().astype(np.float32),
                         "ig_delta": float(conv[d].item())})
    return rows


# Rows to arrays
def aggregate_ig_rows(rows):
    """The rows stacked into the array `ig_TU` and the table `meta`."""
    if not rows:
        return None
    meta = pd.DataFrame({k: [r[k] for r in rows] for k in
                         ("clone_id", "target_bin", "draw_idx", "s", "ig_delta")})
    return {
        "ig_TU": np.stack([r["ig_TU"] for r in rows], axis=0),
        "meta": meta
    }


# Sweep over the evaluation clones
def run_ig_sweep(scTNT_model, gen_head, w_lat, b_lat, z_mask, gen_data, eval_clones,
                 context_cutoff, context_block_size, n_ctx_draws, device, seed_everything, seed,
                 *, n_steps=16, seed_parts=("ig",), small_test=None, tqdm_fn=lambda x, **k: x):
    """Integrated gradients over the evaluation clones with one model, as `aggregate_ig_rows` returns them."""
    import random as _random
    seed_everything(seed)
    items = list(eval_clones.items())
    if small_test:
        items = items[:small_test]
    rows = []
    for clone_id, bins_dict in tqdm_fn(items, desc=f"IG sweep ({n_steps} steps)"):
        # Target bins after the cutoff; the clone needs a context bin too
        target_bins = sorted(b for b in bins_dict if b > context_cutoff)
        if not target_bins or not any(b <= context_cutoff for b in bins_dict):
            continue
        rng_seed = stable_seed(*seed_parts, clone_id, "own")
        rows.extend(run_ig_for_clone(
            scTNT_model, gen_head, w_lat, b_lat, z_mask,
            clone_id, bins_dict, target_bins, gen_data,
            context_cutoff, context_block_size, n_ctx_draws, device, _random.Random(rng_seed), n_steps=n_steps))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return aggregate_ig_rows(rows)


# ============================================================
# Clone-weighted attribution
# ============================================================

# Row weights
def add_row_weights(meta, clone_bin_weights):
    """Per row, the weight of its forecast bin within its clone."""
    out = meta.copy()
    out["bin_weight"] = [float(clone_bin_weights.get(int(c), {}).get(int(b), 0.0))
                         for c, b in zip(out["clone_id"], out["target_bin"])]
    n_rows_cb = out.groupby(["clone_id", "target_bin"])["draw_idx"].transform("count").astype(float)
    out["row_weight"] = out["bin_weight"] / n_rows_cb
    sum_w_clone = out.groupby("clone_id")["row_weight"].transform("sum")
    out["row_weight"] = np.where(sum_w_clone > 0, out["row_weight"] / sum_w_clone, 0.0)
    return out


# Clone-level means
def clone_weighted_means(A, meta):
    """Per clone with positive weight, the row-weighted mean of `A` over the clone's rows, (clones, G)."""
    clone_ids = meta["clone_id"].to_numpy(dtype=int)
    weights = meta["row_weight"].to_numpy(dtype=np.float64)
    rows = []
    for cid in sorted(np.unique(clone_ids)):
        m = (clone_ids == cid) & (weights > 0)
        if not np.any(m):
            continue
        w = weights[m]
        rows.append(((A[m] * w[:, None]).sum(axis=0) / max(w.sum(), 1e-12)).astype(np.float32))
    return np.stack(rows, axis=0) if rows else np.zeros((0, A.shape[1]), dtype=np.float32)


# Mean and standard error over clones
def mean_se(mat):
    """Column means and standard errors over the rows (NaN under two rows)."""
    mat = np.asarray(mat, dtype=np.float64)
    if mat.shape[0] == 0:
        return np.full(mat.shape[1], np.nan), np.full(mat.shape[1], np.nan)
    if mat.shape[0] == 1:
        return mat.mean(axis=0), np.full(mat.shape[1], np.nan)
    return mat.mean(axis=0), mat.std(axis=0, ddof=1) / np.sqrt(mat.shape[0])


# One-sample t-test over clones
def p_ttest_1samp(mat, popmean=0.0):
    """Per column, the p-value of a one-sample t-test of the rows against `popmean`."""
    if mat.shape[0] < 3:
        return np.full(mat.shape[1], np.nan, dtype=np.float32)
    return ttest_1samp(mat, popmean=popmean, axis=0, nan_policy="omit").pvalue.astype(np.float32)


# ============================================================
# Volcano plot
# ============================================================

# Gene labels in the gutters
def _place_gutter_callouts(ax, pts, palette, gap_frac=0.048, gutter_frac=0.2, pad_frac=0.04,
                           *, label_fontsize=8, marker_size=28, leader_lw=0.5):
    """Gene labels in the left and right gutters, each with a leader line to its point."""
    if not pts:
        return
    xmin, xmax = ax.get_xlim()
    w = xmax - xmin
    ax.set_xlim(xmin - gutter_frac * w, xmax + gutter_frac * w)
    xlo, xhi = ax.get_xlim()
    ylo, yhi = ax.get_ylim()
    ysp = yhi - ylo
    gap = gap_frac * ysp
    top_clamp = yhi - 0.02 * ysp
    for side in ("right", "left"):
        sel = [q for q in pts if (q["x"] >= 0) == (side == "right")]
        if not sel:
            continue
        sel.sort(key=lambda q: -q["y"])
        ys, prev = [], None
        for q in sel:
            ty = min(q["y"], top_clamp) if prev is None else min(q["y"], prev - gap)
            ys.append(ty)
            prev = ty
        if ys[-1] < ylo + 0.02 * ysp:  # the column overflowed: shift it up
            shift = (ylo + 0.02 * ysp) - ys[-1]
            ys = [min(y + shift, top_clamp) for y in ys]
        lx = (xhi - pad_frac * w) if side == "right" else (xlo + pad_frac * w)
        ha = "right" if side == "right" else "left"
        for q, ly in zip(sel, ys):
            col = q.get("color") or palette.get(q["cat"], "black")
            fw = "normal" if q.get("nonsig") else "bold"
            ax.scatter([q["x"]], [q["y"]], s=marker_size, facecolors="none", edgecolors=col, lw=0.9, zorder=5)
            ax.annotate(q["name"], xy=(q["x"], q["y"]), xytext=(lx, ly), textcoords="data",
                        ha=ha, va="center", fontsize=label_fontsize, color=col, fontweight=fw, zorder=6,
                        arrowprops=dict(arrowstyle="-", color="0.5", lw=leader_lw, alpha=0.8, shrinkA=0, shrinkB=3))


# Volcano plot
def plot_volcano(
        ax, contrib, neglog10_p, categories, *,
        palette, panel_genes, marker_dict=None, marker_labels=None,
        annotate_top=None, effect_floor=0.02, sig_thr=0.05, title="", xlabel=None,
        marker_hide_nonsig=False, nonsig_color="#9e9e9e",
        dot_size=10, label_fontsize=8, marker_size=28, leader_lw=0.5, legend_fontsize=9
    ):
    """
    Volcano plot: per-gene IG contribution against -log10 p, coloured by category.
        `marker_dict` {gene: class} circles and labels the fate markers in the panel.
        `annotate_top` labels the most significant genes per direction with |contribution| above `effect_floor`.
        `panel_genes` is the gene order behind `contrib` and `neglog10_p`.
    """
    contrib = np.asarray(contrib, dtype=np.float64)
    neglog10_p = np.asarray(neglog10_p, dtype=np.float64)
    categories = np.asarray(categories)
    for cat, color in palette.items():
        m = categories == cat
        if m.any():
            ax.scatter(contrib[m], neglog10_p[m], s=dot_size, c=color, alpha=0.55, edgecolors="none",
                       label=f"{cat} (n={int(m.sum())})")
    ax.axvline(0, color="black", linewidth=0.5)
    ax.axhline(-np.log10(sig_thr), color="black", linestyle=":", linewidth=0.6, label=f"p = {sig_thr}")
    ax.set_xlabel(xlabel or "IG contribution")
    ax.set_ylabel("-log10(p)")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=legend_fontsize, frameon=True)
    if marker_dict:
        up2idx = {g.upper(): i for i, g in enumerate(panel_genes)}
        _ythr = -np.log10(sig_thr)
        pts = []
        for g in marker_dict:
            j = up2idx.get(g.upper())
            if j is None or not np.isfinite(neglog10_p[j]) or not np.isfinite(contrib[j]):
                continue  # not in the panel, or no attribution
            sig = neglog10_p[j] >= _ythr
            if marker_hide_nonsig and not sig:
                continue
            col = palette.get(str(categories[j]), "black") if sig else nonsig_color
            # The drawn label may differ from the panel symbol (Mettl7a is labelled Mettl7a1)
            pts.append(dict(x=float(contrib[j]), y=float(neglog10_p[j]),
                            name=(marker_labels or {}).get(g, g),
                            cat=str(categories[j]), color=col, nonsig=not sig))
        _place_gutter_callouts(ax, pts, palette, label_fontsize=label_fontsize,
                               marker_size=marker_size, leader_lw=leader_lw)
    if annotate_top:
        sig = np.power(10.0, -neglog10_p) < sig_thr
        texts = []
        for side in (1, -1):
            m = sig & (np.sign(contrib) == side) & (np.abs(contrib) > effect_floor)
            idx = np.where(m)[0]
            for j in idx[np.argsort(-neglog10_p[idx])[:annotate_top]]:
                texts.append(ax.text(contrib[j], neglog10_p[j], panel_genes[j], fontsize=label_fontsize, zorder=5))
        try:
            from adjustText import adjust_text
            adjust_text(texts, ax=ax, only_move={"text": "xy", "points": "y"},
                        arrowprops=dict(arrowstyle="-", color="gray", lw=0.6, alpha=0.7))
        except Exception:
            pass
