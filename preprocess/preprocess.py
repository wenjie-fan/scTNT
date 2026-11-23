"""
Functions of the preprocessing notebooks, also imported by `train/`, `evaluation/`, `paper_figures/` and `paper_numbers/`:
    - The input gene panel: curated genes, CollecTRI transcription factors up to a quota, then top HVGs
    - `classify_monos_neu_like_vs_dc_like` and `compute_pseudotime`: the LARRY monocyte classes and pseudotime
    - `assign_pt_qbins`, `clonal_summary` and `split_clones`: the pseudotime bins, clone summary and clone split
    - `mask_pt_qbin`: the bins of the shared LARRY pseudotime restricted to one branch
    - `build_clone_bin_index`: the cells of each kept clone grouped by pseudotime bin
    - `nb_code` and `nb_literal`: the code cells of a notebook and a value read from them
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.append(str(Path(__file__).resolve().parents[1]))

from sctnt_paths import DATA


# ============================================================
# Gene panel
# ============================================================

# Curated genes
def build_manual_gene_list(
    adata,
    state_marker_genes: dict,
    gene_name_col: str = "gene_name",
    scGPT_vocab_path=None,
):
    """
    Curated genes present in the dataset, matched case-insensitively.

    Returns the matched genes in the dataset's own spelling, without duplicates,
    and the map from upper-cased symbol to dataset symbol for every gene of `adata`.
    With `scGPT_vocab_path`, every curated gene must also be in the scGPT vocabulary.
    """
    if gene_name_col in adata.var.columns:
        gene_names = adata.var[gene_name_col].astype(str).tolist()
    else:
        gene_names = adata.var_names.astype(str).tolist()

    upper_to_dataset_gene = {g.upper(): g for g in gene_names}

    manual_genes_upper = []
    for geneset in state_marker_genes.values():
        manual_genes_upper.extend(g.upper() for g in geneset)
    manual_genes_upper = list(dict.fromkeys(manual_genes_upper))

    manual_genes = [
        upper_to_dataset_gene[g]
        for g in manual_genes_upper
        if g in upper_to_dataset_gene
    ]

    missing = set(manual_genes_upper) - set(upper_to_dataset_gene.keys())
    assert len(manual_genes) == len(manual_genes_upper), (
        f"Curated genes missing from the dataset: {missing}"
    )

    if scGPT_vocab_path is not None:
        with open(scGPT_vocab_path, "r") as fh:
            gene_vocab = set(json.load(fh))
        n_in_vocab = sum(1 for g in manual_genes if g.upper() in gene_vocab)
        assert n_in_vocab == len(manual_genes), (
            "Some curated genes are missing from the scGPT vocabulary"
        )

    return manual_genes, upper_to_dataset_gene


# HVG ranking
def compute_hvg_ranking(
    adata,
    n_top_genes: int = 2000,
    layer: str = "counts",
    flavor: str = "seurat_v3",
    gene_name_col: str = "gene_name",
):
    """
    Run scanpy's highly_variable_genes on `adata` in place.
    Return `adata.var` sorted by normalized dispersion.
    """
    import scanpy as sc

    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=n_top_genes,
        layer=layer,
        flavor=flavor,
        inplace=True,
        subset=False,
    )

    hvg_df = adata.var.copy()
    if gene_name_col in hvg_df.columns:
        hvg_df["gene_name"] = hvg_df[gene_name_col].astype(str)
    else:
        hvg_df["gene_name"] = hvg_df.index.astype(str)

    hvg_df = hvg_df.sort_values(by="dispersions_norm", ascending=False)
    return hvg_df


# CollecTRI transcription factor candidates
def prepare_tf_candidates(
    adata,
    hvg_df: pd.DataFrame,
    upper_to_dataset_gene: dict,
    collectri_df: pd.DataFrame,
    n_top_hvgs: int = 2000,
    min_detect_frac: float = 0.03,
    counts_layer: str = "counts",
):
    """
    CollecTRI transcription factors in the dataset, and those not yet among the top HVGs.

    Adds `detect_frac` (fraction of cells with a count) to `adata.var` when absent.
    Returns the matched TFs as a list and a set, the TFs already in the top `n_top_hvgs`,
    and the table of the remaining TFs with `detect_frac >= min_detect_frac`.
    """
    collectri_tfs_upper = (
        collectri_df["source"]
        .astype(str).str.upper()
        .drop_duplicates().tolist()
    )

    collectri_tfs = [
        upper_to_dataset_gene[g]
        for g in collectri_tfs_upper
        if g in upper_to_dataset_gene
    ]
    collectri_tfs = list(dict.fromkeys(collectri_tfs))
    collectri_tfs_set = set(collectri_tfs)

    print(f"Total CollecTRI TFs in resource: {len(collectri_tfs_upper)}")
    print(f"CollecTRI TFs matched to dataset: {len(collectri_tfs)}")

    top_hvgs = hvg_df["gene_name"].head(n_top_hvgs).astype(str).tolist()
    existing_tf_hvgs = list(dict.fromkeys(
        g for g in top_hvgs if g in collectri_tfs_set
    ))
    print(f"Existing CollecTRI TFs already in top {n_top_hvgs} HVGs: "
          f"{len(existing_tf_hvgs)}")

    if "detect_frac" not in adata.var.columns:
        X_counts = adata.layers[counts_layer]
        adata.var["detect_frac"] = np.asarray((X_counts > 0).mean(axis=0)).ravel()

    if "detect_frac" not in hvg_df.columns:
        hvg_df["detect_frac"] = adata.var["detect_frac"]

    tf_df = hvg_df[hvg_df["gene_name"].isin(collectri_tfs_set)].copy()
    missing_tf_df = tf_df[~tf_df["gene_name"].isin(existing_tf_hvgs)].copy()
    missing_tf_df = missing_tf_df[missing_tf_df["detect_frac"] >= min_detect_frac].copy()

    print(f"Missing CollecTRI TFs after detect_frac filter: {len(missing_tf_df)}")
    return collectri_tfs, collectri_tfs_set, existing_tf_hvgs, missing_tf_df


# TF ranking
def rank_tfs_by_edge_overlap(
    missing_tf_df: pd.DataFrame,
    collectri_df: pd.DataFrame,
    collectri_tfs: list,
    upper_to_dataset_gene: dict,
    hvg_df: pd.DataFrame,
    manual_genes: list,
    top_hvg_target_space: int = 2000,
):
    """
    Candidate TFs ranked by how many of their CollecTRI targets fall in the modelled gene space.

    The gene space is the top `top_hvg_target_space` HVGs plus the curated genes.
    Returns the ranked gene names and the candidate table with the target counts
    (`n_targets_in_gene_space`, `n_manual_targets`, `n_both_targets`).
    """
    target_gene_space = set(
        hvg_df["gene_name"].head(top_hvg_target_space).astype(str).tolist()
    )
    target_gene_space.update(manual_genes)

    edges = collectri_df.copy()
    edges["source"] = edges["source"].astype(str).str.upper()
    edges["target"] = edges["target"].astype(str).str.upper()

    collectri_tfs_upper = set(g.upper() for g in collectri_tfs)
    dataset_genes_upper = set(upper_to_dataset_gene.keys())

    edges = edges[edges["source"].isin(collectri_tfs_upper)].copy()
    edges = edges[edges["target"].isin(dataset_genes_upper)].copy()

    edges["source_gene"] = edges["source"].map(upper_to_dataset_gene)
    edges["target_gene"] = edges["target"].map(upper_to_dataset_gene)
    edges = edges[edges["target_gene"].isin(target_gene_space)].copy()

    tf_target_counts = (
        edges.groupby("source_gene")["target_gene"]
        .nunique().reset_index(name="n_targets_in_gene_space")
    )

    manual_gene_set = set(manual_genes)
    tf_manual_counts = (
        edges[edges["target_gene"].isin(manual_gene_set)]
        .groupby("source_gene")["target_gene"]
        .nunique().reset_index(name="n_manual_targets")
    )

    df = missing_tf_df.merge(
        tf_target_counts, how="left",
        left_on="gene_name", right_on="source_gene",
    ).drop(columns=["source_gene"], errors="ignore")

    df = df.merge(
        tf_manual_counts, how="left",
        left_on="gene_name", right_on="source_gene",
    ).drop(columns=["source_gene"], errors="ignore")

    df["n_targets_in_gene_space"] = df["n_targets_in_gene_space"].fillna(0).astype(int)
    df["n_manual_targets"] = df["n_manual_targets"].fillna(0).astype(int)
    df["n_both_targets"] = df["n_manual_targets"] + df["n_targets_in_gene_space"]

    edge_sort_cols = ["n_both_targets", "dispersions_norm"]
    edge_ascending = [False, False]
    if "means" in df.columns:
        edge_sort_cols.append("means")
        edge_ascending.append(False)

    ranked = (
        df.sort_values(edge_sort_cols, ascending=edge_ascending)["gene_name"]
        .astype(str).tolist()
    )

    return ranked, df


# Gene panel assembly
def build_gene_panel(
    manual_genes: list,
    selected_tfs_ranked: list,
    hvg_df: pd.DataFrame,
    collectri_tfs_set: set,
    panel_size: int = 2000,
    tf_quota: int = 200,
):
    """
    The input gene panel:
        - The curated genes
        - TFs in the given order up to `tf_quota`
        - Top non-TF HVGs up to `panel_size`.
    Returns the panel, the selected TFs and a few counts.
    """
    manual_genes = list(dict.fromkeys([str(g) for g in manual_genes]))

    manual_tf_genes = [g for g in manual_genes if g in collectri_tfs_set]

    # TFs up to the quota
    selected_tfs = []
    seen_tfs = set()

    for g in manual_tf_genes:
        if g not in seen_tfs:
            selected_tfs.append(g)
            seen_tfs.add(g)

    for g in selected_tfs_ranked:
        if g not in seen_tfs:
            selected_tfs.append(g)
            seen_tfs.add(g)
        if len(selected_tfs) >= tf_quota:
            break

    # The panel
    selected_genes = []
    seen_genes = set()

    for g in manual_genes:
        if g not in seen_genes:
            selected_genes.append(g)
            seen_genes.add(g)

    for g in selected_tfs:
        if g not in seen_genes:
            selected_genes.append(g)
            seen_genes.add(g)

    non_tf_hvgs = [
        str(g) for g in hvg_df["gene_name"].tolist()
        if str(g) not in collectri_tfs_set
    ]

    for g in non_tf_hvgs:
        if g not in seen_genes:
            selected_genes.append(g)
            seen_genes.add(g)
        if len(selected_genes) >= panel_size:
            break

    selected_genes = selected_genes[:panel_size]

    # Counts
    selected_genes_set = set(selected_genes)
    n_manual_kept = sum(g in selected_genes_set for g in manual_genes)
    n_tf_kept = sum(g in selected_genes_set for g in collectri_tfs_set)
    n_non_tf_kept = len(selected_genes_set) - n_tf_kept

    stats = {
        "panel_size": len(selected_genes),
        "manual_kept": n_manual_kept,
        "manual_total": len(manual_genes),
        "tf_kept": n_tf_kept,
        "non_tf_kept": n_non_tf_kept,
    }

    return selected_genes, selected_tfs, stats


# AnnData subsetting
def subset_adata_to_panel(adatas, selected_genes):
    """
    Subset every AnnData to `selected_genes`, matched case-insensitively against the first one's `var_names`.
    """
    ref = adatas[0]
    var_name_map = {g.upper(): g for g in ref.var_names}
    matched = [var_name_map[g.upper()] for g in selected_genes if g.upper() in var_name_map]

    result = []
    for ad in adatas:
        sub = ad[:, matched].copy()
        sub.uns["train_hvg_names"] = matched
        result.append(sub)
    return result


# CollecTRI network snapshot
def load_collectri(organism: str = "mouse") -> pd.DataFrame:
    """The CollecTRI network from the pinned snapshot."""
    import os
    import decoupler as dc
    # Kept as a file because decoupler maps the fixed Zenodo release to mouse with an unversioned HCOP table.
    snap = f"{DATA}/resources/collectri_{organism}.parquet"
    if os.path.exists(snap):
        return pd.read_parquet(snap)
    # decoupler >= 2.0 API
    net = dc.op.collectri(organism=organism, remove_complexes=False)
    os.makedirs(os.path.dirname(snap), exist_ok=True)
    net.to_parquet(snap)
    return net


# CollecTRI edges inside a panel
def count_surviving_collectri_edges(panel_genes, collectri_df):
    """The CollecTRI edges with source and target both in the panel: their number and the edge table."""
    panel_genes_upper = set(g.upper() for g in panel_genes)
    tmp = collectri_df.copy()
    tmp["source"] = tmp["source"].astype(str).str.upper()
    tmp["target"] = tmp["target"].astype(str).str.upper()
    tmp = tmp[tmp["source"].isin(panel_genes_upper) & tmp["target"].isin(panel_genes_upper)].copy()
    return len(tmp), tmp


# ============================================================
# LARRY monocyte classes and pseudotime
# ============================================================

# Graph smoothing
def _row_normalize_sparse(A: sparse.spmatrix) -> sparse.csr_matrix:
    A = A.tocsr()
    rs = np.asarray(A.sum(axis=1)).ravel()
    rs[rs == 0] = 1.0
    inv = 1.0 / rs
    return (sparse.diags(inv) @ A).tocsr()


def _smooth_n_rounds(
    P_row: sparse.csr_matrix,
    x: np.ndarray,
    n_rounds: int,
    beta: float = 0.1,
) -> np.ndarray:
    """Graph smoothing as in Weinreb et al.: y <- beta * y + (1 - beta) * P y, repeated n_rounds times."""
    y = x.astype(np.float64, copy=True)
    for _ in range(int(n_rounds)):
        y = (P_row @ y) * (1 - beta) + y * beta
    return np.asarray(y).ravel()


# LARRY monocyte classes
def classify_monos_neu_like_vs_dc_like(
    adata,
    clone_col="clone_id",
    celltype_col="cell_type",
    monocyte_label="Monocyte",
    neu_fate_labels=("Neutrophil",),
    dc_fate_labels=("Ccr7_DC", "pDC", "DC"),
    connectivities_key="connectivities",
    n_smooth=10,
    beta=0.1,
    raw_key="mo_raw_neu_minus_dc",
    smooth_key="mo_smooth_neu_minus_dc",
    class_key="mo_like_class",
):
    """
    Split monocytes into neutrophil-like and DC-like, as in Weinreb et al. (supplement 11.1).

    Per monocyte, the raw score is the share of its non-monocyte clonemates that are neutrophils
    minus the share that are dendritic cells (0 without a clone or without such clonemates).
    The score is smoothed over the monocyte neighbour graph and split at its median.
    The raw, smoothed scores and the class are written to `adata.obs`.
    """
    obs = adata.obs
    if connectivities_key not in adata.obsp:
        raise ValueError(f"Run sc.pp.neighbors first so adata.obsp['{connectivities_key}'] exists.")

    has_clone = obs[clone_col].to_numpy() >= 0

    # Fate of every cell, so clonemates can be counted
    ct = obs[celltype_col].astype(str).to_numpy()
    is_mono = np.isin(ct, [monocyte_label])
    is_neu_fate = np.isin(ct, list(neu_fate_labels))
    is_dc_fate  = np.isin(ct, list(dc_fate_labels))

    # Non-monocyte clonemates per clone
    clone_ids = obs[clone_col].to_numpy()
    non_mono = (~is_mono) & has_clone

    df = pd.DataFrame({
        "clone": clone_ids[non_mono].astype(int),
        "is_neu": is_neu_fate[non_mono].astype(int),
        "is_dc":  is_dc_fate[non_mono].astype(int),
    })

    if len(df) == 0:
        obs[raw_key] = np.where(is_mono, 0.0, np.nan)
        obs[smooth_key] = np.where(is_mono, 0.0, np.nan)
        obs[class_key] = pd.Categorical(np.where(is_mono, "DC-like", None), categories=["Neu-like", "DC-like"])
        return adata

    g = df.groupby("clone", sort=False)
    n_non_mono = g.size()
    n_neu = g["is_neu"].sum()
    n_dc  = g["is_dc"].sum()

    frac_neu = (n_neu / n_non_mono).astype(float)
    frac_dc  = (n_dc  / n_non_mono).astype(float)

    raw_by_clone = (frac_neu - frac_dc)

    # Raw score of each monocyte
    raw_full = np.full(adata.n_obs, np.nan, dtype=np.float64)
    mono_idx = np.where(is_mono)[0]

    # 0 for monocytes without a clone
    raw_full[mono_idx] = 0.0

    # 0 also when the clone has no clonemates in either fate
    mono_has_clone = mono_idx[has_clone[mono_idx]]
    if len(mono_has_clone) > 0:
        mono_cl = clone_ids[mono_has_clone].astype(int)

        n_neu_m = n_neu.reindex(mono_cl).fillna(0).to_numpy()
        n_dc_m  = n_dc.reindex(mono_cl).fillna(0).to_numpy()

        raw_vals = raw_by_clone.reindex(mono_cl).fillna(0.0).to_numpy()
        no_fate_clonemates = (n_neu_m == 0) & (n_dc_m == 0)
        raw_vals[no_fate_clonemates] = 0.0

        raw_full[mono_has_clone] = raw_vals

    obs[raw_key] = raw_full

    # Smooth over the monocyte-only neighbour graph
    ad_m = adata[is_mono].copy()
    A = ad_m.obsp[connectivities_key]
    A.setdiag(0)
    A.eliminate_zeros()
    P = _row_normalize_sparse(A)

    raw_m = ad_m.obs[raw_key].to_numpy(dtype=np.float64)
    smooth_m = _smooth_n_rounds(P, raw_m, n_rounds=n_smooth, beta=0.1)
    smooth_full = np.full(adata.n_obs, np.nan, dtype=np.float64)
    smooth_full[mono_idx] = smooth_m
    obs[smooth_key] = smooth_full

    # Median split; ties go to DC-like
    med = np.nanmedian(smooth_m)
    cls = np.array([None] * adata.n_obs, dtype=object)
    cls[mono_idx] = np.where(smooth_m > med, "Neu-like", "DC-like")
    obs[class_key] = pd.Categorical(cls, categories=["Neu-like", "DC-like"])

    return adata


# Graph-smoothing pseudotime
def quantile_normalize_0_1(x: np.ndarray) -> np.ndarray:
    # Rank-based mapping to [0, 1]
    order = np.argsort(x)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.linspace(0.0, 1.0, num=len(x), endpoint=True)
    return ranks


def compute_pseudotime(
    adata,
    connectivities_key="connectivities",
    mpp_label="undiff",
    celltype_col="cell_type",
    traj_mask=None,
    n_iter=300,
    beta=0.1,
    key_added="mo_pseudotime",
):
    if connectivities_key not in adata.obsp:
        raise ValueError(f"Run sc.pp.neighbors first so adata.obsp['{connectivities_key}'] exists.")

    if traj_mask is None:
        raise ValueError("Please provide traj_mask (boolean mask over adata.obs).")

    traj_mask = np.asarray(traj_mask, dtype=bool)

    # Neighbour graph restricted to the trajectory cells
    ad = adata[traj_mask].copy()

    A = ad.obsp[connectivities_key]
    A.setdiag(0)
    A.eliminate_zeros()
    A = _row_normalize_sparse(A)

    # Root cells: undifferentiated cells of day 2
    is_mpp = (ad.obs[celltype_col].astype(str).to_numpy() == str(mpp_label)) & (ad.obs['day'] == '2')

    # Smoothing leaves high values near the root
    s = _smooth_n_rounds(A, is_mpp, n_rounds=n_iter, beta=beta)

    # Pseudotime grows with the distance from the root
    pt = 1.0 - quantile_normalize_0_1(s)

    # NaN outside the trajectory
    full = np.full(adata.n_obs, np.nan, dtype=np.float64)
    full[np.where(traj_mask)[0]] = pt
    adata.obs[key_added] = full

    return adata


# ============================================================
# Pseudotime bins and clones
# ============================================================

# Pseudotime bins
def assign_pt_qbins(
    adata,
    pt_col=None,
    pt_mask_col=None,
    n_bins=20,
    out_col=None,
):
    """Quantile bins of a pseudotime: obs[out_col] gets 0..n_bins-1 (-1 when unassigned), uns the bin edges."""
    if out_col is None:
        out_col = "pt_qbin"

    # Cells with a pseudotime, within the mask when given
    pt = adata.obs[pt_col]
    mask = np.isfinite(pt)
    if pt_mask_col is not None and pt_mask_col in adata.obs.columns:
        mask &= adata.obs[pt_mask_col].to_numpy(dtype=bool)

    qbin = np.full(adata.n_obs, -1, dtype=np.int16)
    pt_valid = pt[mask]
    if pt_valid.size == 0:
        print(f"Warning: No valid cells found for {pt_col} binning.")
        adata.obs[out_col] = qbin
        adata.uns[f"{out_col}_edges"] = []
        adata.uns[f"{out_col}_n_bins"] = 0
        return out_col

    bins, edges = pd.qcut(
        pt_valid,
        q=n_bins,
        labels=False,
        duplicates="drop",
        retbins=True,
    )
    qbin[mask] = bins.to_numpy()

    adata.obs[out_col] = qbin
    actual_n_bins = len(edges) - 1
    adata.obs[f"{out_col}_category"] = pd.Categorical(
        qbin,
        categories=range(actual_n_bins),
        ordered=True
    )
    adata.uns[f"{out_col}_edges"] = edges.astype(float)
    adata.uns[f"{out_col}_n_bins"] = actual_n_bins
    return out_col


def mask_pt_qbin(adata, src_col, mask_col, out_col):
    """Copy a shared bin column under a trajectory mask; masked cells get -1."""
    src = adata.obs[src_col].to_numpy(dtype=np.int16)
    mask = adata.obs[mask_col].to_numpy(dtype=bool) & (src >= 0)
    vals = np.full(adata.n_obs, -1, dtype=np.int16)
    vals[mask] = src[mask]
    adata.obs[out_col] = vals
    n_bins = int(adata.uns.get(f"{src_col}_n_bins", vals[vals >= 0].max() + 1 if np.any(vals >= 0) else 0))
    adata.obs[f"{out_col}_category"] = pd.Categorical(vals, categories=range(n_bins), ordered=True)
    if f"{src_col}_edges" in adata.uns:
        adata.uns[f"{out_col}_edges"] = np.asarray(adata.uns[f"{src_col}_edges"], dtype=float).copy()
    adata.uns[f"{out_col}_n_bins"] = n_bins
    return out_col


# Clone summary
def clonal_summary(
    adata,
    pt_bin_col="pt_qbin",
    traj_mask_col=None,
    clone_col="clone_id",
):
    """One row per clone: its cells, occupied bins, first and last bin, and bin span."""
    obs = adata.obs
    assert np.all(obs["n_clone"] == 1)

    mask = (obs[clone_col].values >= 0)
    if traj_mask_col is not None and traj_mask_col in obs.columns:
        mask &= obs[traj_mask_col].values.astype(bool)

    if pt_bin_col in obs.columns:
        # Only cells with a bin
        mask &= (obs[pt_bin_col].values >= 0)
    else:
        raise ValueError(f"Column '{pt_bin_col}' not found in adata.obs")

    df = pd.DataFrame({
        "clone": obs.loc[mask, clone_col].astype(int).values,
        "bin": obs.loc[mask, pt_bin_col].astype(int).values
    })
    if df.empty:
        return pd.DataFrame(columns=["n_cells", "n_occupied_bins", "bin_min", "bin_max", "bin_span"])

    g = df.groupby("clone", sort=False)

    out = pd.DataFrame(index=g.groups.keys())
    out.index.name = "clone_id"

    out["n_cells"] = g.size()
    out["n_occupied_bins"] = g["bin"].nunique()
    out["bin_min"] = g["bin"].min()
    out["bin_max"] = g["bin"].max()
    out["bin_span"] = out["bin_max"] - out["bin_min"]

    return out.sort_index()


# Clone bin index
def build_clone_bin_index(
    adata,
    keep_clones,
    clone_col="clone_id",
    pt_bin_col="pt_qbin",
):
    """{clone: {bin: cell indices}} for the kept clones; cells without a bin (-1) are left out."""
    keep_clones_set = set(np.asarray(keep_clones, dtype=int))
    df = pd.DataFrame({
        "clone": adata.obs[clone_col].values.astype(int),
        "bin": adata.obs[pt_bin_col].values.astype(int),
        "idx": np.arange(adata.n_obs)
    })
    df = df[df["bin"] >= 0]
    df = df[df["clone"].isin(keep_clones_set)]
    out = {}
    for clone_id, group in df.groupby("clone"):
        out[clone_id] = {}
        for bin_id, subgroup in group.groupby("bin"):
            out[clone_id][bin_id] = subgroup["idx"].values
    return out


# Clone split
def split_clones(clone_ids, train=0.7, val=0.1, seed=0):
    """Random split of the clone ids into train, val and test arrays."""
    clone_ids = np.asarray(clone_ids, dtype=int)
    clone_ids = np.sort(clone_ids)
    assert 0 <= train <= 1 and 0 <= val <= 1 and train + val <= 1, \
        "Require 0<=train,val<=1 and train+val<=1"
    rng = np.random.default_rng(seed)
    perm = rng.permutation(clone_ids)
    n = len(perm)
    n_train = int(np.floor(train * n))
    n_val = int(np.floor(val * n))
    return {
        "train": perm[:n_train],
        "val": perm[n_train:n_train + n_val],
        "test": perm[n_train + n_val:]
    }


# ============================================================
# Notebook readers
# ============================================================

# Code cells of a notebook and a value read from them
def nb_code(path):
    """The code cells of a notebook."""
    nb = json.loads(Path(path).read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def nb_literal(src, pattern, cast=int):
    """The value a pattern captures in a notebook's source."""
    m = re.search(pattern, src, re.M)
    if m is None:
        raise AssertionError(f"literal not found: {pattern}")
    return cast(m.group(1))
