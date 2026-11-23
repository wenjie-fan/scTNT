"""
Functions of the training notebooks:
    - `GenerationCloneDataset` and `create_generation_iterator`: one cell sequence per clone and epoch, as a DataLoader
    - `transplant_all`: the tensors of one module copied into another where name and shape match
    - `batch_spearman`: the Spearman correlation of each row of a batch
    - `generation_train` and `generation_eval`: one training epoch and one validation pass over the precomputed latents
    - `generation_fit`: the training loop, with the smoothed validation metrics, the checkpoints and early stopping
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import wandb

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
if str(MODEL_DIR) not in sys.path:
    sys.path.append(str(MODEL_DIR))

from generation_head import mog_nll_loss
from scTNT_config import seed_everything


# ============================================================
# Loaders
# ============================================================

# Cell sequences from clones
class GenerationCloneDataset(Dataset):
    """
    One cell sequence per clone and epoch: a target cell and its sampled history.

    A target cell is drawn from a bin with at least `min_context` clone cells in earlier bins.
    Its history is chained backward, each predecessor drawn from the clone's unpicked cells in earlier bins with an RBF kernel
    on the latent distance to the current cell (temperature `eps` times the median squared distance; `eps` 0 takes the nearest cell).

    With `diverse_gap`, a random number of the chain's cells nearest the target is dropped, so the forecast horizon varies.
    The chain's W cells nearest the target then form the context, in pseudotime order, padded with the last cell when shorter than W.

    Items:
        ctx_idx: (W,) the context cell indices
        ctx_pos: (W,) their pseudotime bins
        ctx_mask: (W,) True at the valid positions
        target_idx: the target cell
        target_pos: its pseudotime bin
    """
    def __init__(self, clone_bin_index, feat_cpu, bin_arr,
                 context_block_size, eps=0.05, min_context=1,
                 diverse_gap=True, base_seed=0):
        self.cbi = clone_bin_index
        self.feat = feat_cpu  # (N, D) latents of every cell, numpy
        self.bin_arr = bin_arr  # (N,) the pseudotime bin of every cell
        self.W = int(context_block_size)
        self.eps = float(eps)
        self.min_context = int(min_context)
        self.diverse_gap = bool(diverse_gap)
        self.base_seed = int(base_seed)

        # The clones with an eligible target bin, and those bins
        self.clone_ids = []
        self._eligible_target_bins = {}
        for cid, bins_dict in clone_bin_index.items():
            sorted_bins = sorted(bins_dict.keys())
            cum_below = 0
            elig = []
            for b in sorted_bins:
                if cum_below >= self.min_context:
                    elig.append(b)
                cum_below += len(bins_dict[b])
            if elig:
                self.clone_ids.append(cid)
                self._eligible_target_bins[cid] = np.asarray(elig, dtype=np.int64)

    def __len__(self):
        return len(self.clone_ids)

    def _sample_backward_chain(self, target_cell, target_bin, bins_dict, rng):
        """The chain from the target back through the clone's earlier bins, each step drawn with the RBF kernel."""
        chain = [int(target_cell)]
        picked = {int(target_cell)}
        current = int(target_cell)
        current_bin = int(target_bin)
        while True:
            candidates = []
            for b, cells in bins_dict.items():
                if b < current_bin:
                    for c in cells:
                        if c not in picked:
                            candidates.append(c)
            if not candidates:
                break
            cand = np.asarray(candidates, dtype=np.int64)
            diff = self.feat[cand] - self.feat[current]
            d2 = np.einsum("ij,ij->i", diff, diff).astype(np.float64)
            if self.eps == 0.0:
                next_cell = int(cand[int(np.argmin(d2))])
            else:
                scale = float(np.median(d2)) if len(d2) > 1 else float(d2[0] + 1e-9)
                temp = self.eps * max(scale, 1e-12)
                logits = -d2 / temp
                logits -= logits.max()
                probs = np.exp(logits)
                s = probs.sum()
                if not np.isfinite(s) or s <= 0:
                    next_cell = int(cand[int(np.argmin(d2))])
                else:
                    probs = probs / s
                    next_cell = int(rng.choice(cand, p=probs))
            chain.append(next_cell)
            picked.add(next_cell)
            current = next_cell
            current_bin = int(self.bin_arr[current])
        return chain

    def sample_for_clone(self, clone_id, rng):
        """One draw for a clone: the chain, the context cells with their bins, the target cell and bin, and the gap."""
        bins_dict = self.cbi[clone_id]
        elig = self._eligible_target_bins[clone_id]
        target_bin = int(elig[rng.integers(0, len(elig))])
        target_cell = int(rng.choice(bins_dict[target_bin]))

        chain = self._sample_backward_chain(target_cell, target_bin, bins_dict, rng)

        backward = chain[1:]
        B = len(backward)
        if self.diverse_gap and B > 0:
            max_gap_eff = max(1, B - self.min_context + 1)
            gap = int(rng.integers(1, max_gap_eff + 1))
        else:
            gap = 1
        ctx_slice = backward[gap-1 : gap-1 + self.W]
        ctx_cells = list(reversed(ctx_slice))
        ctx_times = [int(self.bin_arr[c]) for c in ctx_cells]

        if len(ctx_cells) == 0:
            fallback = [int(c) for b in bins_dict if b < target_bin for c in bins_dict[b]]
            if fallback:
                pick = int(rng.choice(fallback))
                ctx_cells = [pick]
                ctx_times = [int(self.bin_arr[pick])]

        return {
            "chain": chain,
            "ctx_cells": ctx_cells,
            "ctx_times": ctx_times,
            "target_cell": int(target_cell),
            "target_bin": int(target_bin),
            "gap": int(gap),
        }

    def __getitem__(self, idx):
        clone_id = self.clone_ids[idx]
        rng = np.random.default_rng(np.random.SeedSequence([self.base_seed, int(idx)]))

        sample = self.sample_for_clone(clone_id, rng)
        ctx_cells = sample["ctx_cells"]
        ctx_times = sample["ctx_times"]
        target_cell = sample["target_cell"]
        target_bin = sample["target_bin"]

        valid_len = len(ctx_cells)
        pad_len = self.W - valid_len
        ctx_idx_t = torch.tensor(ctx_cells, dtype=torch.long)
        ctx_pos_t = torch.tensor(ctx_times, dtype=torch.long)
        ctx_mask_t = torch.ones(valid_len, dtype=torch.bool)
        if pad_len > 0:
            last_cell = ctx_cells[-1]
            last_time = ctx_times[-1]
            ctx_idx_t = torch.cat([ctx_idx_t, torch.full((pad_len,), last_cell, dtype=torch.long)])
            ctx_pos_t = torch.cat([ctx_pos_t, torch.full((pad_len,), last_time, dtype=torch.long)])
            ctx_mask_t = torch.cat([ctx_mask_t, torch.zeros(pad_len, dtype=torch.bool)])

        return (ctx_idx_t, ctx_pos_t, ctx_mask_t,
                torch.tensor(target_cell, dtype=torch.long),
                torch.tensor(target_bin,  dtype=torch.long))


def create_generation_iterator(
    clone_bin_index: dict,
    feat_cpu: np.ndarray,
    bin_arr: np.ndarray,
    context_block_size: int,
    batch_size: int,
    *,
    eps: float,
    min_context: int = 1,
    diverse_gap: bool = True,
    seed: int = 42,
):
    """
    A DataLoader over the clone bin index, one item per clone and epoch.

    Built once; the caller reseeds it per epoch through `loader.dataset.base_seed` and `loader.sampler.generator`.
    """
    ds = GenerationCloneDataset(
        clone_bin_index=clone_bin_index,
        feat_cpu=feat_cpu,
        bin_arr=bin_arr,
        context_block_size=context_block_size,
        eps=eps,
        min_context=min_context,
        diverse_gap=diverse_gap,
        base_seed=seed,
    )
    generator = torch.Generator().manual_seed(int(seed))
    sampler = torch.utils.data.RandomSampler(ds, replacement=False, generator=generator)
    return DataLoader(
        ds, batch_size=batch_size, sampler=sampler,
        num_workers=0, pin_memory=True, drop_last=False,
    )


# ============================================================
# Helpers
# ============================================================

# Tensors copied between modules
def transplant_all(dst_module: nn.Module, src_module: nn.Module):
    """Copy src_module's tensors into dst_module where name and shape match; returns the copied, mismatched and missing names."""
    dst_sd = dst_module.state_dict()
    src_sd = src_module.state_dict()
    copied, shape_mismatch, missing = [], [], []
    for k, v in src_sd.items():
        if k not in dst_sd:
            missing.append(k)
            continue
        if dst_sd[k].shape != v.shape:
            shape_mismatch.append(k)
            continue
        dst_sd[k] = v
        copied.append(k)
    dst_module.load_state_dict(dst_sd, strict=False)
    return {"copied": copied, "shape_mismatch": shape_mismatch, "missing": missing}


# Spearman correlation per row
@torch.no_grad()
def batch_spearman(pred, target):
    """Spearman correlation between the rows of pred and target (B, G), one value per row."""
    def _rank(x):
        return x.argsort(dim=-1).argsort(dim=-1).float()
    rp, rt = _rank(pred), _rank(target)
    rp = rp - rp.mean(dim=-1, keepdim=True)
    rt = rt - rt.mean(dim=-1, keepdim=True)
    return (rp * rt).sum(dim=-1) / (rp.norm(dim=-1) * rt.norm(dim=-1) + 1e-12)


# ============================================================
# Training and validation steps
# ============================================================

# One training epoch
def generation_train(scTNT_model, gen_head, train_loader, latents_train, gen_data_train, optimizer, config, epoch):
    """One training epoch from the precomputed latents; the loader is reseeded with the epoch."""
    scTNT_model.train()
    scTNT_model.geneGPT.eval()
    scTNT_model.context_decoder.eval()
    gen_head.train()
    train_loader.dataset.base_seed = config.seed + epoch
    train_loader.sampler.generator.manual_seed(config.seed + epoch)

    for ctx_idx, ctx_pos, ctx_mask, tgt_idx, tgt_pos in train_loader:
        optimizer.zero_grad()
        ctx_idx = ctx_idx.to(config.device)
        ctx_pos = ctx_pos.to(config.device)
        ctx_mask = ctx_mask.to(config.device)
        tgt_idx = tgt_idx.to(config.device)
        tgt_pos = tgt_pos.to(config.device)

        # Forecast of the target latent from the context latents
        x_ctx = latents_train[ctx_idx]  # (B, W, D)
        gen_output = scTNT_model.forward_generation_from_latents(
            x_ctx=x_ctx,
            pos_ids=ctx_pos,
            target_pos=tgt_pos,
            z_mask=gen_head.z_mask,
            pad_mask=ctx_mask,
        )
        z_target = latents_train[tgt_idx]  # (B, D)
        mog_output = gen_head(gen_output['query_hid'], gen_output['tau'])
        pi = mog_output['pi']
        entropy = -(pi * torch.log(pi + 1e-12)).sum(dim=-1).mean()

        # Decoded MSE: each component mean decoded by the frozen decoder, weighted by its mixing weight
        B_cur, K_cur, D_cur = mog_output['mu'].shape
        mu_per_k = mog_output['mu'].reshape(B_cur * K_cur, 1, D_cur)  # (B*K, 1, D)
        gene_ids_dec = gen_data_train['gene_ids'][:1].expand(B_cur * K_cur, -1).unsqueeze(1)  # (B*K, 1, G+1)
        bl_dec = gen_data_train['batch_labels'][tgt_idx].repeat_interleave(K_cur).unsqueeze(1)  # (B*K, 1)
        pred_per_k = scTNT_model.scGPT_decode(mu_per_k, gene_ids_dec, bl_dec)['output']  # (B*K, G+1)
        pred_per_k = pred_per_k.reshape(B_cur, K_cur, -1)  # (B, K, G+1)
        target_expr = gen_data_train['values'][tgt_idx]  # (B, G+1)
        sq_per_k = ((pred_per_k[:, :, 1:] - target_expr[:, 1:].unsqueeze(1)) ** 2).mean(dim=-1)  # (B, K)
        decoded_mse = (pi * sq_per_k).sum(dim=-1).mean()
        # The top component's decoded expression, for the Spearman correlation below
        top_k_log = pi.argmax(dim=-1)
        pred_expr = pred_per_k[torch.arange(B_cur, device=pi.device), top_k_log]  # (B, G+1)

        # Loss and update
        nll_loss = mog_nll_loss(z_target, mog_output['mu'], mog_output['pi'], mog_output['sigma2'])
        loss = nll_loss + config.gen_decoded_mse_weight * decoded_mse + config.gen_entropy_weight * entropy
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(scTNT_model.cellGPT.parameters()) + list(gen_head.parameters()), 1.0)
        optimizer.step()

        # Logging
        with torch.no_grad():
            pi_max = mog_output['pi'].max(dim=-1).values.mean()
            sigma2_mean = mog_output['sigma2'].mean()
            spearman = batch_spearman(pred_expr[:, 1:].detach(), target_expr[:, 1:]).mean()
        metrics = {
            "gen_train/loss": loss.item(),
            "gen_train/nll": nll_loss.item(),
            "gen_train/decoded_mse": decoded_mse.item(),
            "gen_train/entropy": entropy.item(),
            "gen_train/pi_max": pi_max.item(),
            "gen_train/spearman": spearman.item(),
            "gen_train/sigma2": sigma2_mean.item(),
            "gen_train/log_sigma2_0": gen_head.log_sigma2_0.item(),
        }
        for group in optimizer.param_groups:
            metrics[f"lr/{group['name']}"] = group['lr']
        wandb.log(metrics)


# One validation pass
@torch.no_grad()
def generation_eval(scTNT_model, gen_head, loader, latents, gen_data, config, logger, mode="valid", epoch=0):
    """
    Average NLL, decoded MSE, Spearman correlation, maximal mixing weight and entropy over one pass of a split's loader.

    `mode` names the split in the logged metrics; the loader is reseeded with `epoch`.
    """
    scTNT_model.eval()
    gen_head.eval()
    loader.dataset.base_seed = config.seed + epoch
    loader.sampler.generator.manual_seed(config.seed + epoch)

    total_nll = 0.0
    total_mse = 0.0
    total_decoded_mse = 0.0
    total_pi_max = 0.0
    total_spearman = 0.0
    total_entropy = 0.0
    total_count = 0

    for ctx_idx, ctx_pos, ctx_mask, tgt_idx, tgt_pos in loader:
        ctx_idx = ctx_idx.to(config.device)
        ctx_pos = ctx_pos.to(config.device)
        ctx_mask = ctx_mask.to(config.device)
        tgt_idx = tgt_idx.to(config.device)
        tgt_pos = tgt_pos.to(config.device)

        # Forecast of the target latent from the context latents
        x_ctx = latents[ctx_idx]  # (B, W, D)
        gen_output = scTNT_model.forward_generation_from_latents(
            x_ctx=x_ctx,
            pos_ids=ctx_pos,
            target_pos=tgt_pos,
            z_mask=gen_head.z_mask,
            pad_mask=ctx_mask,
        )
        z_target = latents[tgt_idx]  # (B, D)
        mog_output = gen_head(gen_output['query_hid'], gen_output['tau'])
        B = ctx_idx.shape[0]

        # NLL, latent MSE of the top component, maximal mixing weight and entropy, summed over the batch
        nll = mog_nll_loss(z_target, mog_output['mu'], mog_output['pi'], mog_output['sigma2'], reduce='sum')
        top_k = mog_output['pi'].argmax(dim=-1)
        mu_top = mog_output['mu'][torch.arange(len(top_k)), top_k]
        mse = ((mu_top - z_target) ** 2).sum()
        pi = mog_output['pi']
        pi_max_sum = pi.max(dim=-1).values.sum()
        entropy_sum = -(pi * torch.log(pi + 1e-12)).sum(dim=-1).sum()

        # Spearman correlation and decoded MSE of the mixture mean decoded to gene space
        mu_mix = (mog_output['pi'].unsqueeze(-1) * mog_output['mu']).sum(dim=1)
        gene_ids_dec = gen_data['gene_ids'][:1].expand(B, -1)
        bl_dec = gen_data['batch_labels'][tgt_idx]
        pred_expr = scTNT_model.scGPT_decode(mu_mix.unsqueeze(1), gene_ids_dec.unsqueeze(1), bl_dec.unsqueeze(1))['output']
        target_expr = gen_data['values'][tgt_idx]
        spearman_sum = batch_spearman(pred_expr[:, 1:], target_expr[:, 1:]).sum()
        decoded_mse_per_elem = ((pred_expr[:, 1:] - target_expr[:, 1:]) ** 2).mean()

        total_nll += nll.item()
        total_mse += mse.item()
        total_decoded_mse += decoded_mse_per_elem.item() * B
        total_pi_max += pi_max_sum.item()
        total_spearman += spearman_sum.item()
        total_entropy += entropy_sum.item()
        total_count += B

    avg_nll = total_nll / total_count
    avg_mse = total_mse / total_count
    avg_decoded_mse = total_decoded_mse / total_count
    avg_pi_max = total_pi_max / total_count
    avg_spearman = total_spearman / total_count
    avg_entropy = total_entropy / total_count

    wandb.log({
        f"gen_{mode}/nll": avg_nll,
        f"gen_{mode}/mse": avg_mse,
        f"gen_{mode}/decoded_mse": avg_decoded_mse,
        f"gen_{mode}/pi_max": avg_pi_max,
        f"gen_{mode}/spearman": avg_spearman,
        f"gen_{mode}/entropy": avg_entropy,
    })
    logger.info(f"[{mode}] NLL={avg_nll:.4f}, decoded_MSE={avg_decoded_mse:.4f}, pi_max={avg_pi_max:.4f}, "
               f"spearman={avg_spearman:.4f}, entropy={avg_entropy:.4f}")
    return avg_nll, avg_decoded_mse, avg_spearman, avg_pi_max, avg_entropy


# ============================================================
# Training loop
# ============================================================

# All epochs, with the checkpoints and early stopping
def generation_fit(
    scTNT_model, gen_head, train_loader, valid_loader, latents_train, latents_valid, gen_data_train, gen_data_valid,
    optimizer, scheduler, config, logger, save_dir,
):
    """The training loop: smoothed validation metrics, two checkpoints and early stopping; closes the W&B run."""
    # Exponentially smoothed validation metrics and the best values seen
    smoothed_nll = None
    smoothed_decoded_mse = None
    smoothed_pi_max = None
    smoothed_spearman = None
    smoothed_entropy = None
    smoothed_loss = None
    best_cycle_loss = np.inf
    cycles_without_improve = 0

    best_loss_smoothed = np.inf
    best_loss_epoch = -1

    for epoch in range(config.gen_epochs):
        seed_everything(config.seed + epoch)

        generation_train(scTNT_model, gen_head, train_loader, latents_train, gen_data_train, optimizer, config, epoch)

        # The training split is not evaluated: it would add about 30% to the epoch time
        # generation_eval(scTNT_model, gen_head, train_loader, latents_train, gen_data_train, config, logger,
        #                 mode="train", epoch=epoch)
        val_nll, val_decoded_mse, val_spearman, val_pi_max, val_entropy = generation_eval(
            scTNT_model, gen_head, valid_loader, latents_valid, gen_data_valid, config, logger, mode="valid", epoch=epoch,
        )
        val_loss = (val_nll
                    + config.gen_decoded_mse_weight * val_decoded_mse
                    + config.gen_entropy_weight * val_entropy)

        if smoothed_decoded_mse is None:
            smoothed_nll = val_nll
            smoothed_decoded_mse = val_decoded_mse
            smoothed_pi_max = val_pi_max
            smoothed_spearman = val_spearman
            smoothed_entropy = val_entropy
        else:
            smoothed_nll = config.EMA_alpha * smoothed_nll + (1 - config.EMA_alpha) * val_nll
            smoothed_decoded_mse = config.EMA_alpha * smoothed_decoded_mse + (1 - config.EMA_alpha) * val_decoded_mse
            smoothed_pi_max = config.EMA_alpha * smoothed_pi_max + (1 - config.EMA_alpha) * val_pi_max
            smoothed_spearman = config.EMA_alpha * smoothed_spearman + (1 - config.EMA_alpha) * val_spearman
            smoothed_entropy = config.EMA_alpha * smoothed_entropy + (1 - config.EMA_alpha) * val_entropy

        smoothed_loss = (smoothed_nll
                         + config.gen_decoded_mse_weight * smoothed_decoded_mse
                         + config.gen_entropy_weight * smoothed_entropy)

        wandb.log({
            "gen_valid/epoch": epoch,
            "gen_valid/loss": val_loss,
            "gen_valid/loss_smoothed": smoothed_loss,
            "gen_valid/nll_smoothed": smoothed_nll,
            "gen_valid/decoded_mse_smoothed": smoothed_decoded_mse,
            "gen_valid/pi_max_smoothed": smoothed_pi_max,
            "gen_valid/spearman_smoothed": smoothed_spearman,
            "gen_valid/entropy_smoothed": smoothed_entropy,
        })

        # Checkpoint at the minimal smoothed validation loss
        if smoothed_loss < best_loss_smoothed:
            best_loss_smoothed = smoothed_loss
            best_loss_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": scTNT_model.state_dict(),
                "gen_head_state_dict": gen_head.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_loss_smoothed": best_loss_smoothed,
                "smoothed_nll": smoothed_nll,
                "smoothed_decoded_mse": smoothed_decoded_mse,
                "smoothed_entropy": smoothed_entropy,
                "selection_criterion": "min smoothed validation loss (nll + lambda_mse*decoded_mse + lambda_entropy*entropy)",
            }, save_dir / "generation_best_loss_model.pt")

        # Early stopping after a cosine cycle without improvement of the smoothed validation loss
        if (epoch + 1) % config.CAWR_t0 == 0:
            cycle_num = (epoch + 1) // config.CAWR_t0
            if smoothed_loss < best_cycle_loss:
                best_cycle_loss = smoothed_loss
                cycles_without_improve = 0
                logger.info(f"[cycle {cycle_num}, epoch {epoch}] "
                            f"Loss improved (smoothed_loss={smoothed_loss:.4f}, "
                            f"spearman={smoothed_spearman:.4f}, pi_max={val_pi_max:.4f})")
            else:
                cycles_without_improve += 1
                logger.info(f"[cycle {cycle_num}, epoch {epoch}] "
                            f"No loss improvement: {smoothed_loss:.4f} vs {best_cycle_loss:.4f}. "
                            f"Patience: {cycles_without_improve}/{config.PATIENCE_CYCLES}")
                if cycles_without_improve >= config.PATIENCE_CYCLES:
                    logger.info(f"Early stopping at epoch {epoch}. Best loss model at epoch {best_loss_epoch}.")
                    break

        scheduler.step()

        # The latest state
        torch.save({
            "epoch": epoch,
            "model_state_dict": scTNT_model.state_dict(),
            "gen_head_state_dict": gen_head.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }, save_dir / "generation_latest_model.pt")

    wandb.finish()
    print(f"Training complete.")
    print(f"  generation_best_loss_model.pt         (min smoothed validation loss):       epoch {best_loss_epoch}, value={best_loss_smoothed:.4f}")
    print(f"  generation_latest_model.pt            (final epoch)")
