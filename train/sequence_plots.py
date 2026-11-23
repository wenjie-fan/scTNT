"""
Plots of the cell sequences the training sampler draws: sequences over a UMAP, and one clone with its sampled sequences.

In a training notebook, once the loaders exist:
    from sequence_plots import items_to_sequences, plot_cell_sequences, plot_clone_sampling
    plot_cell_sequences(adata_tr, items_to_sequences([train_loader.dataset[i] for i in range(5)]), color="cell_type")
    plot_clone_sampling(train_loader.dataset, clone_id, adata_tr, "pt_qbin_dual", n_samples=2, seed=1)
`latent_umap` replaces the expression UMAP by one of the geneGPT latents, the space the sampler measures distances in.
"""
import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt


# Sequences as index arrays
def items_to_sequences(items):
    """Context cells and the target of each dataset item as one index array in pseudotime order, padding dropped."""
    sequences = []
    for ctx_idx, _, ctx_mask, tgt_idx, _ in items:
        valid = ctx_mask.cpu().numpy().astype(bool)
        sequences.append(np.concatenate([ctx_idx.cpu().numpy()[valid], [int(tgt_idx)]]))
    return sequences


# UMAP of the geneGPT latents
def latent_umap(adata, latents, seed=0, flip=(1, 1)):
    """
    Replace `adata.obsm['X_umap']` by a UMAP of per-cell latents.

    latents: (N, D) array aligned with `adata.obs`
    flip: a sign per axis, to orient the map
    """
    adata.obsm["X_latent"] = np.asarray(latents)
    sc.pp.neighbors(adata, use_rep="X_latent", random_state=seed)
    sc.tl.umap(adata, random_state=seed)
    adata.obsm["X_umap"] = adata.obsm["X_umap"] * np.array(flip, dtype=adata.obsm["X_umap"].dtype)


# Sequences over the UMAP
def plot_cell_sequences(adata, sequences, ax=None, color="celltype", figsize=(8, 6)):
    """
    Draw cell sequences as lines over the UMAP of `adata`, the first cell as a circle and the target as a triangle.

    sequences: index arrays in pseudotime order with the target last (`items_to_sequences`)
    color: the obs column of the background map, or None for no background
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    if color is not None:
        sc.pl.umap(adata, color=color, ax=ax, show=False, legend_fontsize=11, palette="Accent", frameon=False, alpha=0.7)
        ax.set_title("")
    for seq in sequences:
        xy = adata.obsm["X_umap"][np.asarray(seq)]
        ax.plot(xy[:, 0], xy[:, 1], linewidth=2, alpha=0.7)
        ax.scatter(xy[0, 0], xy[0, 1], marker="o", color="k", s=50)
        ax.scatter(xy[-1, 0], xy[-1, 1], marker="^", color="k", s=50)
    return fig, ax


# One clone and its sampled sequences
def plot_clone_sampling(dataset, clone_id, adata, bin_col, n_samples=1, seed=0, ax=None, figsize=(8, 6)):
    """
    Draw one clone's cells over the UMAP of `adata`, coloured by pseudotime bin, with sequences drawn by `dataset`.

    dataset: a GenerationCloneDataset over the clone index that holds `clone_id`
    bin_col: the obs column of the pseudotime bins (`pt_qbin_dual`, `pt_qbin_mo` or `pt_qbin`)

    Returns the figure and the axes; a clone without an eligible target bin is drawn without sequences.
    """
    if clone_id not in dataset.cbi:
        raise ValueError(f"clone {clone_id} is not in the clone index")
    bins_dict = dataset.cbi[clone_id]
    clone_cells = np.concatenate([np.asarray(v) for v in bins_dict.values()])
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    # Every cell, coloured by bin: the category column and its palette where the file has them
    cat_col = f"{bin_col}_category"
    if cat_col in adata.obs:
        sc.pl.umap(adata, color=cat_col, ax=ax, show=False, frameon=False, alpha=0.5, title="")
        palette = dict(zip(adata.obs[cat_col].cat.categories, adata.uns.get(f"{cat_col}_colors", [])))
        clone_colors = [palette.get(c, "#cccccc") for c in adata.obs[cat_col].values[clone_cells]]
    else:
        sc.pl.umap(adata, color=bin_col, ax=ax, show=False, frameon=False, alpha=0.5, title="")
        bins = adata.obs[bin_col].to_numpy()
        norm = plt.Normalize(bins[bins >= 0].min(), bins.max())
        clone_colors = plt.get_cmap("viridis")(norm(bins[clone_cells]))

    # The clone's cells, edged in black
    xy = adata.obsm["X_umap"][clone_cells]
    ax.scatter(xy[:, 0], xy[:, 1], c=clone_colors, s=70, edgecolors="black", linewidths=0.7, alpha=1.0, zorder=3)

    n_bins = len(bins_dict)
    if clone_id not in dataset.clone_ids:
        ax.set_title(f"clone {clone_id}: {n_bins} bins, no eligible target bin", fontsize=14)
        return fig, ax

    # The sequences, the first cell as a circle and the target as a triangle
    rng = np.random.default_rng(seed)
    for _ in range(n_samples):
        sample = dataset.sample_for_clone(clone_id, rng)
        xy = adata.obsm["X_umap"][np.array(sample["ctx_cells"] + [sample["target_cell"]])]
        ax.plot(xy[:, 0], xy[:, 1], linewidth=1, color="k", alpha=0.9, zorder=4)
        ax.scatter(xy[0, 0], xy[0, 1], marker="o", color="k", s=80, zorder=5)
        ax.scatter(xy[-1, 0], xy[-1, 1], marker="^", color="k", s=80, zorder=5)
    ax.set_title(f"clone {clone_id}: {n_bins} bins, {len(clone_cells)} cells; "
                 f"{dataset.W} context cells, eps {dataset.eps}", fontsize=14)
    return fig, ax
