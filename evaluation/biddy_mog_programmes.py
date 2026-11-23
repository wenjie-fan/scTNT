"""
The decoded gene programmes of the two mixture-of-Gaussians components, CellTag reprogramming task.

For each cell of the evaluation cohort and its target bins, scTNT forecasts the cell at that bin from the cell alone.
Both components are decoded and separated by a kNN on the reconstructed committed cells of the test split.
The rows of a cell are averaged over its target bins.

Writes `cache/biddy_sectionB/fig3_mog_decoded.npz`, read by `fig3_biddy.ipynb` and `02_results_celltag.ipynb`.

Run: `cd evaluation && python biddy_mog_programmes.py`
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from fate_knn import build_knn_classifier, score_cells
from biddy_fate_setup import setup_all, compute_geneGPT_ae_recon_subset, GEN_CONTEXT_SIZE, SEED, seed_everything
from forecast_lib import build_target_bins_per_cell, collect_mog, decode_latents

_HERE = Path(__file__).resolve().parent
OUT = _HERE / "cache" / "biddy_sectionB" / "fig3_mog_decoded.npz"


def compute():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ns = setup_all(split="test", device=device, fit_knn=False)
    adata, model, gen_head, z_mask = ns.adata, ns.model, ns.gen_head, ns.z_mask
    gen_data = ns.gen_data
    gene_names = np.array([str(g) for g in adata.var["gene_name"].values])

    # kNN classifier, reprogrammed against dead-end, on the reconstruction by the autoencoder geneGPT
    ct = adata.obs["celltype"].astype(str).values
    ref_idx = np.where(np.isin(ct, list(ns.classes)))[0]
    ref_expr = compute_geneGPT_ae_recon_subset(model, gen_data, ref_idx, device)
    clf = build_knn_classifier(ref_expr, ct[ref_idx])

    # Evaluation cohort
    eval_df = ns.eval_cells_df

    # Target bins
    tgt = build_target_bins_per_cell(eval_df, adata.obs["pt_qbin"].astype(int), "pt_qbin")

    # The two components of the forecast from the single cell, decoded to expression
    seed_everything(SEED)
    df = collect_mog(model, gen_head, z_mask, eval_df, tgt, gen_data, GEN_CONTEXT_SIZE, device, bin_col="pt_qbin")
    d0 = decode_latents(model, np.stack(df["mu_0"].values), gen_data, device)
    d1 = decode_latents(model, np.stack(df["mu_1"].values), gen_data, device)

    # The component the kNN scores as more reprogrammed is the reprogrammed component
    s0 = score_cells(clf, d0, target_class=ns.target_class)
    s1 = score_cells(clf, d1, target_class=ns.target_class)
    c0_is_rep = s0 >= s1
    dec_rep = np.where(c0_is_rep[:, None], d0, d1)
    dec_fail = np.where(c0_is_rep[:, None], d1, d0)
    pi_rep_row = np.where(c0_is_rep, df["pi_0"].values, df["pi_1"].values)

    # One profile per cell, the mean over its target bins
    rr = pd.DataFrame({"cell_idx": df["cell_idx"].values, "pi_reprog": pi_rep_row, "ri": np.arange(len(df))})
    cell_ids = np.array(sorted(rr["cell_idx"].unique()))
    grp = rr.groupby("cell_idx")
    rep_cell = np.stack([dec_rep[grp.get_group(c)["ri"].values].mean(0) for c in cell_ids])
    fail_cell = np.stack([dec_fail[grp.get_group(c)["ri"].values].mean(0) for c in cell_ids])
    gt_cell = eval_df.loc[cell_ids, "gt_p_reprog"].to_numpy()
    pi_cell = np.array([grp.get_group(c)["pi_reprog"].mean() for c in cell_ids])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, gene_names=gene_names, cell_ids=cell_ids, gt_p_reprog=gt_cell, pi_reprog=pi_cell,
             dec_reprog=rep_cell.astype(np.float32), dec_failed=fail_cell.astype(np.float32))
    print(f"saved {OUT}: {len(cell_ids)} cells x {len(gene_names)} genes")
    return OUT


if __name__ == "__main__":
    compute()
