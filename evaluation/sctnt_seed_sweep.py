"""
The five-seed sweep of scTNT: training and fate readout per seed, then the ensemble, for the three fate tasks.

Per seed, the task's training and prediction notebooks run with `SCTNT_SEED` set and the prediction parquet is kept as
`{stem}_seed{s}.parquet`. The ensemble parquet is the mean of every prediction column across seeds; the summary CSV
holds the Pearson r of `summary_col` against the clonal ground truth per seed, their mean and SD, and the ensemble's r.
Read by `paper_figures/` and `paper_numbers/`.

Run: `cd evaluation && python sctnt_seed_sweep.py --section sectionB`
     `SCTNT_CONTEXT_SIZE=1 python sctnt_seed_sweep.py --section sectionB --tag AblateW`  (the SI's W = 2 model)
"""
import argparse, os, shutil, subprocess, sys
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from sctnt_paths import TRAIN_CKPTS

CKPT_REL  = "generation_best_loss_model.pt"
ARCH      = ROOT / "evaluation" / "_seed_runs"
JUP       = str(Path(sys.executable).with_name("jupyter"))
SEEDS_DEF = "42,0,1,2,3"

SECTIONS = {
    "sectionB": dict(
        train_nb=ROOT / "train" / "weinreb_scTNT_generation.ipynb",
        read_nb=ROOT / "evaluation" / "weinreb_fate_prediction.ipynb",
        dataset="weinreb_neumo",
        cache=ROOT / "evaluation" / "cache" / "dual_branch_sectionB",
        parquets=["fate_prediction_tf_tier1_plus_tier2_mixture_percell"],
        key="cell_idx", pred_prefix="scTNT_p_neu", summary_col="scTNT_p_neu_gene_uniform",
        gt_col="gt_p_neu", summary="sctnt_seed_sweep_summary.csv"),
    "mo": dict(
        train_nb=ROOT / "train" / "weinreb_scTNT_generation_mo.ipynb",
        read_nb=ROOT / "evaluation" / "weinreb_fate_prediction_mo.ipynb",
        dataset="weinreb_mo",
        cache=ROOT / "evaluation" / "cache" / "mo_only",
        parquets=["fate_prediction_tf_mo_mixture_clone_level"],
        key="clone_id", pred_prefix="scTNT_pred_neu_frac",
        summary_col="scTNT_pred_neu_frac_within_mono_uniform",
        gt_col="gt_neu_frac", summary="sctnt_mo_seed_sweep_summary.csv"),
    "biddy": dict(
        train_nb=ROOT / "train" / "biddy_scTNT_generation.ipynb",
        read_nb=ROOT / "evaluation" / "biddy_fate_prediction.ipynb",
        dataset="biddy",
        cache=ROOT / "evaluation" / "cache" / "biddy_sectionB",
        parquets=["biddy_fate_prediction_percell"],
        key="cell_name", pred_prefix=("t1", "t2"), summary_col="t1_gene_uniform",
        gt_col="gt_p_reprog", summary="sctnt_biddy_seed_sweep_summary.csv"),
}


def seed_ckpt(cfg, s):
    return TRAIN_CKPTS / f"dev_{cfg['dataset']}_seed{s}" / CKPT_REL


def _run(nb_path, out_name, seed, extra_env=None):
    """Run the notebook with SCTNT_SEED set, move the executed copy to ARCH and return the names of its cell errors."""
    cwd = nb_path.parent
    ARCH.mkdir(exist_ok=True)
    subprocess.run(
        [JUP, "nbconvert", "--to", "notebook", "--execute", "--allow-errors",
         "--ExecutePreprocessor.timeout=86400", "--ExecutePreprocessor.kernel_name=python3",
         "--output", out_name, nb_path.name],
        cwd=str(cwd), env={**os.environ, "MPLBACKEND": "Agg", "SCTNT_SEED": str(seed),
                           **(extra_env or {})})
    out = cwd / out_name
    errs = []
    if out.exists():
        enb = nbformat.read(out, as_version=4)
        errs = [o.get("ename") for c in enb.cells if c.cell_type == "code"
                for o in c.get("outputs", []) if o.get("output_type") == "error"]
        shutil.move(str(out), str(ARCH / out_name))
    return errs


def sweep(cfg, seeds, retrain):
    canon = {p: cfg["cache"] / f"{p}.parquet" for p in cfg["parquets"]}
    bak = {p: cfg["cache"] / f"{p}.parquet.bak" for p in cfg["parquets"]}
    if cfg["tag"]:
        print(f"[tag={cfg['tag']}] tagged run: the notebooks write into their own cache; no backup", flush=True)
    for p in cfg["parquets"]:
        if not cfg["tag"] and canon[p].exists() and not bak[p].exists():
            shutil.copy(canon[p], bak[p])
            print(f"backed up {canon[p].name} -> {bak[p].name}", flush=True)
    tag = cfg["dataset"]
    for s in seeds:
        ck = seed_ckpt(cfg, s)
        if ck.exists() and not retrain:
            print(f"[{tag} seed {s}] train: checkpoint exists, reusing {ck.parent.name}", flush=True)
        else:
            print(f"[{tag} seed {s}] train ...", flush=True)
            errs = _run(cfg["train_nb"], f"{cfg['train_nb'].stem}{cfg['suffix']}_seed{s}_run.ipynb", s,
                        extra_env=cfg["env"])
            if errs or not ck.exists():
                print(f"[{tag} seed {s}] training failed (errors {errs[:2]}, checkpoint {ck.exists()}); no readout",
                      flush=True)
                continue
            print(f"[{tag} seed {s}] trained -> {ck.parent.name}", flush=True)
        print(f"[{tag} seed {s}] readout ...", flush=True)
        # The prediction notebook derives its checkpoint path from SCTNT_SEED alone; a tagged run pins its own
        errs = _run(cfg["read_nb"], f"{cfg['read_nb'].stem}{cfg['suffix']}_seed{s}_run.ipynb", s,
                    extra_env={**cfg["env"],
                               **({"SCTNT_GEN_CKPT_OVERRIDE": str(ck)} if cfg["tag"] else {})})
        if errs:
            print(f"[{tag} seed {s}] readout failed (errors {errs[:2]}); its parquet is not kept", flush=True)
            continue
        for p in cfg["parquets"]:
            shutil.copy(canon[p], cfg["cache"] / f"{p}_seed{s}.parquet")
        print(f"[{tag} seed {s}] readout done -> {len(cfg['parquets'])} parquet(s) _seed{s}", flush=True)
    if not cfg["tag"]:
        for p in cfg["parquets"]:
            if bak[p].exists():
                shutil.copy(bak[p], canon[p])
        print("restored the backed-up parquet(s)", flush=True)


def ensemble(cfg, seeds):
    import numpy as np, pandas as pd
    from scipy.stats import pearsonr
    key = cfg["key"]
    for p in cfg["parquets"]:
        dfs = {s: pd.read_parquet(cfg["cache"] / f"{p}_seed{s}.parquet")
               for s in seeds if (cfg["cache"] / f"{p}_seed{s}.parquet").exists()}
        if len(dfs) < 2:
            print(f"ensemble[{p}]: only {len(dfs)} per-seed parquet(s), two or more needed; skipped", flush=True)
            continue
        base = dfs[min(dfs)].set_index(key).copy()
        pred_cols = [c for c in base.columns if c.startswith(cfg["pred_prefix"])]
        for c in pred_cols:
            base[c] = pd.concat([dfs[s].set_index(key)[c] for s in dfs], axis=1).mean(axis=1)
        ens = base.reset_index()
        ens.to_parquet(cfg["cache"] / f"{p}_ensemble.parquet", index=False)
        print(f"ensemble[{p}]: {len(ens)} {key} x {len(dfs)} seeds, {len(pred_cols)} prediction columns "
              f"-> {p}_ensemble.parquet", flush=True)

    hp = next(p for p in cfg["parquets"]
              if cfg["summary_col"] in pd.read_parquet(cfg["cache"] / f"{p}_seed{min(seeds)}.parquet").columns)
    dfs = {s: pd.read_parquet(cfg["cache"] / f"{hp}_seed{s}.parquet")
           for s in seeds if (cfg["cache"] / f"{hp}_seed{s}.parquet").exists()}
    hc, gtc = cfg["summary_col"], cfg["gt_col"]

    def _r(d):
        gt = d.set_index(key)[gtc].astype(float)
        pr = d.set_index(key)[hc].astype(float)
        m = np.isfinite(gt.values) & np.isfinite(pr.values)
        return round(float(pearsonr(pr.values[m], gt.values[m])[0]), 4)
    rows = [{"seed": s, "r": _r(dfs[s])} for s in dfs]
    rs = np.array([x["r"] for x in rows])
    ens = pd.read_parquet(cfg["cache"] / f"{hp}_ensemble.parquet")
    rows += [{"seed": "MEAN", "r": round(float(rs.mean()), 4)},
             {"seed": "SD", "r": round(float(rs.std(ddof=1)), 4)},
             {"seed": "ENSEMBLE", "r": _r(ens)}]
    out = cfg["cache"] / "baseline" / cfg["summary"]
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nsummary -> {out}\n" + pd.DataFrame(rows).to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description="The five-seed sweep of scTNT: training and fate readout per seed, "
                                             "then the ensemble and the summary.")
    ap.add_argument("--section", default="sectionB", choices=list(SECTIONS), help="the fate task")
    ap.add_argument("--seeds", default=SEEDS_DEF, help="comma-separated")
    ap.add_argument("--retrain", action="store_true", help="train even where the seed's checkpoint exists")
    ap.add_argument("--ensemble-only", action="store_true",
                    help="no training or readout; the ensemble and the summary from the per-seed parquets in the cache")
    ap.add_argument("--tag", default="", help="names an ablation run: its checkpoints, cache, summary and executed "
                                              "notebooks take the suffix _TAG; the paper's files are not touched")
    a = ap.parse_args()
    cfg = dict(SECTIONS[a.section])
    cfg["tag"] = a.tag
    cfg["env"] = {}
    cfg["suffix"] = ""
    if a.tag:
        assert a.tag.replace("_", "").isalnum(), f"--tag must be alphanumeric/underscore, got {a.tag!r}"
        assert a.section == "sectionB", "--tag is wired for the sectionB notebooks only"
        cfg["suffix"] = f"_{a.tag}"
        cfg["dataset"] = f"{cfg['dataset']}_{a.tag}"
        cfg["cache"] = cfg["cache"].parent / f"{cfg['cache'].name}_{a.tag}"
        cfg["summary"] = cfg["summary"].replace(".csv", f"_{a.tag}.csv")
        cfg["env"] = {"SCTNT_RUN_TAG": f"_{a.tag}", "SCTNT_CACHE_TAG": a.tag}
        assert cfg["cache"] != SECTIONS[a.section]["cache"], "the tagged cache must differ from the paper's"
        print(f"tagged run '{a.tag}'\n"
              f"  checkpoints -> {TRAIN_CKPTS}/dev_{cfg['dataset']}_seed*\n"
              f"  cache       -> {cfg['cache']}\n  summary     -> {cfg['summary']}\n"
              f"  ablation setting from the environment: "
              f"SCTNT_CONTEXT_SIZE={os.environ.get('SCTNT_CONTEXT_SIZE', 'unset')}", flush=True)
    seeds = [int(x) for x in a.seeds.split(",")]
    if not a.ensemble_only:
        sweep(cfg, seeds, a.retrain)
    ensemble(cfg, seeds)


if __name__ == "__main__":
    main()
