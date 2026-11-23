"""
Functions of the pretraining notebooks:
    - `prepare_masked_data`: freshly masked inputs for both splits
    - `SeqDataset` and `create_scGPT_iterator`: the masked data as a DataLoader
    - `train` and `valid`: one training epoch and one validation pass of geneGPT
    - `pretrain_fit`: the pretraining loop, with the current and the best checkpoint

Adapted from scGPT's training code (scgpt/trainer.py, MIT licence; notice in THIRD_PARTY_NOTICES.md).
"""
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import wandb
from scgpt import SubsetsBatchSampler
from scgpt.tokenizer import random_mask_value
from scgpt.loss import masked_relative_error, criterion_neg_log_bernoulli

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
if str(MODEL_DIR) not in sys.path:
    sys.path.append(str(MODEL_DIR))

from scTNT_config import seed_everything


# ============================================================
# Masked data and loaders
# ============================================================

# Random masking of both splits
def prepare_masked_data(
    tokenized_train, tokenized_valid, train_batch_ids, valid_batch_ids, config, epoch: int, sort_seq_batch=False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Freshly masked inputs for both splits, packed as the dictionaries the loaders take."""
    masked_values_train = random_mask_value(
        tokenized_train["values"],
        mask_ratio=config.mask_ratio,
        mask_value=config.mask_value,
        pad_value=config.pad_value,
    )
    masked_values_valid = random_mask_value(
        tokenized_valid["values"],
        mask_ratio=config.mask_ratio,
        mask_value=config.mask_value,
        pad_value=config.pad_value,
    )

    print(
        f"random masking at epoch {epoch:3d}, ratio of masked values in train: ",
        f"{(masked_values_train == config.mask_value).sum() / (masked_values_train - config.pad_value).count_nonzero():.4f}",
    )

    input_gene_ids_train, input_gene_ids_valid = tokenized_train["genes"], tokenized_valid["genes"]
    input_values_train, input_values_valid = masked_values_train, masked_values_valid
    target_values_train, target_values_valid = tokenized_train["values"], tokenized_valid["values"]

    tensor_batch_labels_train = torch.from_numpy(train_batch_ids).long()
    tensor_batch_labels_valid = torch.from_numpy(valid_batch_ids).long()

    # Sort the cells by batch label
    if sort_seq_batch:
        train_sort_ids = torch.tensor(np.argsort(train_batch_ids), dtype=torch.long)
        input_gene_ids_train = input_gene_ids_train[train_sort_ids]
        input_values_train = input_values_train[train_sort_ids]
        target_values_train = target_values_train[train_sort_ids]
        tensor_batch_labels_train = tensor_batch_labels_train[train_sort_ids]

        valid_sort_ids = torch.tensor(np.argsort(valid_batch_ids), dtype=torch.long)
        input_gene_ids_valid = input_gene_ids_valid[valid_sort_ids]
        input_values_valid = input_values_valid[valid_sort_ids]
        target_values_valid = target_values_valid[valid_sort_ids]
        tensor_batch_labels_valid = tensor_batch_labels_valid[valid_sort_ids]

    train_data_pt = {
        "gene_ids": input_gene_ids_train,
        "values": input_values_train,
        "target_values": target_values_train,
        "batch_labels": tensor_batch_labels_train,
    }
    valid_data_pt = {
        "gene_ids": input_gene_ids_valid,
        "values": input_values_valid,
        "target_values": target_values_valid,
        "batch_labels": tensor_batch_labels_valid,
    }

    return train_data_pt, valid_data_pt


# Loader over the masked data
class SeqDataset(Dataset):
    def __init__(self, data: Dict[str, torch.Tensor]):
        self.data = data

    def __len__(self):
        return self.data["gene_ids"].shape[0]

    def __getitem__(self, idx):
        return {k: v[idx] for k, v in self.data.items()}


def create_scGPT_iterator(
    data_pt: Dict[str, torch.Tensor],
    config,
    batch_size: int,
    shuffle: bool = False,
    intra_domain_shuffle: bool = False,
    drop_last: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    """A DataLoader over the packed dictionary; with per_seq_batch_sample, a batch never mixes batch labels."""
    dataset = SeqDataset(data_pt)

    if config.per_seq_batch_sample:
        # Cells grouped by batch label
        subsets = []
        batch_labels_array = data_pt["batch_labels"].numpy()
        for batch_label in np.unique(batch_labels_array):
            batch_indices = np.where(batch_labels_array == batch_label)[0].tolist()
            subsets.append(batch_indices)
        data_loader = DataLoader(
            dataset=dataset,
            batch_sampler=SubsetsBatchSampler(
                subsets,
                batch_size,
                intra_subset_shuffle=intra_domain_shuffle,
                inter_subset_shuffle=shuffle,
                drop_last=drop_last,
            ),
            num_workers=num_workers,
            pin_memory=True,
        )
        return data_loader

    data_loader = DataLoader(
        dataset = dataset,
        batch_size = batch_size,
        shuffle = shuffle,
        drop_last = drop_last,
        num_workers = num_workers,
        pin_memory = True,
    )
    return data_loader


# ============================================================
# Training and validation steps
# ============================================================

# One training epoch
def train(
    model: nn.Module, loader: DataLoader, epoch: int,
    config, vocab_GPT, criterion, criterion_dab, optimizer, scheduler, scaler, logger,
) -> None:
    """One training epoch of geneGPT with the scGPT losses."""
    model.train()
    total_loss, total_mse, total_gepc, total_error = 0.0, 0.0, 0.0, 0.0
    log_interval = config.log_interval
    start_time = time.time()
    num_batches = len(loader)

    for batch, batch_data in enumerate(loader):
        input_gene_ids = batch_data["gene_ids"].to(config.device)
        input_values = batch_data["values"].to(config.device)
        target_values = batch_data["target_values"].to(config.device)
        batch_labels = batch_data["batch_labels"].to(config.device)

        src_key_padding_mask = input_gene_ids.eq(vocab_GPT[config.pad_token])  # True at pad tokens
        with torch.amp.autocast('cuda', enabled=config.amp):  # type: ignore
            output_dict = model(
                input_gene_ids,
                input_values,
                src_key_padding_mask,
                batch_labels = batch_labels if config.DSBN else None,
                MVC = config.GEPC,
                ECS = config.ecs_thres > 0,
            )

            # Losses at the masked positions
            masked_positions = input_values.eq(config.mask_value)

            # Masked value prediction from the gene tokens
            loss = loss_mse = criterion(
                output_dict["mlm_output"], target_values, masked_positions
            )
            metrics_to_log = {"train/mse": loss_mse.item()}
            if config.explicit_zero_prob:
                loss_zero_log_prob = criterion_neg_log_bernoulli(
                    output_dict["mlm_zero_probs"], target_values, masked_positions
                )
                loss = loss + loss_zero_log_prob
                metrics_to_log.update({"train/nzlp": loss_zero_log_prob.item()})

            # Masked value prediction from the cell embedding (MVC)
            if config.GEPC:
                loss_gepc = criterion(
                    output_dict["mvc_output"], target_values, masked_positions
                )
                loss = loss + loss_gepc
                metrics_to_log.update({"train/mvc": loss_gepc.item()})
            if config.GEPC and config.explicit_zero_prob:
                loss_gepc_zero_log_prob = criterion_neg_log_bernoulli(
                    output_dict["mvc_zero_probs"], target_values, masked_positions
                )
                loss = loss + loss_gepc_zero_log_prob
                metrics_to_log.update(
                    {"train/mvc_nzlp": loss_gepc_zero_log_prob.item()}
                )

            # Elastic cell similarity
            if config.ecs_thres > 0:
                loss_ecs = 10 * output_dict["loss_ecs"]
                loss = loss + loss_ecs
                metrics_to_log.update({"train/ecs": loss_ecs.item()})

            # Domain adaptation by back-propagation (DAB)
            loss_dab = criterion_dab(output_dict["dab_output"], batch_labels)
            loss = loss + config.dab_weight * loss_dab
            metrics_to_log.update({"train/dab": loss_dab.item()})

        model.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        with warnings.catch_warnings(record=True) as w:
            warnings.filterwarnings("always")
            torch.nn.utils.clip_grad_norm_(  # type: ignore
                model.parameters(),
                1.0,
                error_if_nonfinite = False if scaler.is_enabled() else True,
            )
            if len(w) > 0:
                logger.warning(
                    f"Found infinite gradient. This may be caused by the gradient "
                    f"scaler. The current scale is {scaler.get_scale()}. This warning "
                    "can be ignored if no longer occurs after autoscaling of the scaler."
                )
        scaler.step(optimizer)
        scaler.update()

        metrics_to_log.update({"lr": optimizer.param_groups[0]["lr"]})
        wandb.log(metrics_to_log)

        with torch.no_grad():
            mre = masked_relative_error(
                output_dict["mlm_output"], target_values, masked_positions
            )

        total_loss += loss.item()
        total_mse += loss_mse.item()
        total_gepc += loss_gepc.item() if config.GEPC else 0.0  # type: ignore
        total_error += mre.item()
        if batch % log_interval == 0 and batch > 0:
            lr = scheduler.get_last_lr()[0]
            ms_per_batch = (time.time() - start_time) * 1000 / log_interval
            cur_loss = total_loss / log_interval
            cur_mse = total_mse / log_interval
            cur_gepc = total_gepc / log_interval if config.GEPC else 0.0
            cur_error = total_error / log_interval
            logger.info(
                f"| epoch {epoch:3d} | {batch:3d}/{num_batches:3d} batches | "  # type: ignore
                f"lr {lr:05.4f} | ms/batch {ms_per_batch:5.2f} | "
                f"loss {cur_loss:5.2f} | mse {cur_mse:5.2f} | mre {cur_error:5.2f} |"
                + (f"gepc {cur_gepc:5.2f} |" if config.GEPC else "")
            )
            total_loss, total_mse, total_gepc, total_error = 0.0, 0.0, 0.0, 0.0
            start_time = time.time()


# One validation pass
@torch.no_grad()
def valid(
    model: nn.Module, loader: DataLoader, epoch: int,
    config, vocab_GPT, criterion, criterion_dab, logger, split: str = "valid",
):
    """One pass over a split without gradients: the mean losses, for logging and checkpoint selection."""
    model.eval()
    total_loss, total_mse, total_gepc, total_error = 0.0, 0.0, 0.0, 0.0
    n_batches = len(loader)

    for batch_data in loader:
        input_gene_ids = batch_data["gene_ids"].to(config.device)
        input_values   = batch_data["values"].to(config.device)
        target_values  = batch_data["target_values"].to(config.device)
        batch_labels   = batch_data["batch_labels"].to(config.device)

        src_key_padding_mask = input_gene_ids.eq(vocab_GPT[config.pad_token])
        with torch.amp.autocast('cuda', enabled=config.amp):  # type: ignore
            output_dict = model(
                input_gene_ids,
                input_values,
                src_key_padding_mask,
                batch_labels = batch_labels if config.DSBN else None,
                MVC = config.GEPC,
                ECS = config.ecs_thres > 0,
            )

            masked_positions = input_values.eq(config.mask_value)

            loss = loss_mse = criterion(
                output_dict["mlm_output"], target_values, masked_positions
            )
            if config.explicit_zero_prob:
                loss_zero_log_prob = criterion_neg_log_bernoulli(
                    output_dict["mlm_zero_probs"], target_values, masked_positions
                )
                loss = loss + loss_zero_log_prob
            if config.GEPC:
                loss_gepc = criterion(
                    output_dict["mvc_output"], target_values, masked_positions
                )
                loss = loss + loss_gepc
            else:
                loss_gepc = torch.tensor(0.0, device=loss.device)
            if config.GEPC and config.explicit_zero_prob:
                loss_gepc_zero_log_prob = criterion_neg_log_bernoulli(
                    output_dict["mvc_zero_probs"], target_values, masked_positions
                )
                loss = loss + loss_gepc_zero_log_prob
            if config.ecs_thres > 0:
                loss_ecs = 10 * output_dict["loss_ecs"]
                loss = loss + loss_ecs
            loss_dab = criterion_dab(output_dict["dab_output"], batch_labels)
            loss = loss + config.dab_weight * loss_dab

        mre = masked_relative_error(
            output_dict["mlm_output"], target_values, masked_positions
        )
        total_loss  += loss.item()
        total_mse   += loss_mse.item()
        total_gepc  += loss_gepc.item()
        total_error += mre.item()

    mean_loss  = total_loss / max(n_batches, 1)
    mean_mse   = total_mse  / max(n_batches, 1)
    mean_gepc  = total_gepc / max(n_batches, 1) if config.GEPC else 0.0
    mean_error = total_error / max(n_batches, 1)

    wandb.log(
        {
            f"{split}/loss": mean_loss,
            f"{split}/mse": mean_mse,
            f"{split}/mre": mean_error,
            **({f"{split}/mvc": mean_gepc} if config.GEPC else {}),
            "epoch": epoch,
        }
    )
    logger.info(
        f"[{split}] epoch {epoch:3d} | "
        f"loss {mean_loss:5.3f} | mse {mean_mse:5.3f} | mre {mean_error:5.3f}"
        + (f" | mvc {mean_gepc:5.3f}" if config.GEPC else "")
    )

    return mean_loss, mean_mse, mean_error


# ============================================================
# Training loop
# ============================================================

# All epochs, with the current and the best checkpoint
def pretrain_fit(
    scTNT_model, tokenized_train, tokenized_valid, train_batch_ids, valid_batch_ids, adata_tr,
    config, vocab_GPT, criterion, criterion_dab, optimizer, scheduler, scaler, logger, save_dir, n_epochs: int,
) -> int:
    """The pretraining loop: fresh masks every epoch, the current and the best checkpoint; returns the last epoch."""
    best_val_loss = float("inf")

    for epoch in range(1, n_epochs + 1):

        seed_everything(config.seed + epoch)

        # Fresh masks and loaders every epoch
        train_data_pt, valid_data_pt = prepare_masked_data(
            tokenized_train, tokenized_valid, train_batch_ids, valid_batch_ids, config,
            epoch=epoch,
            sort_seq_batch=config.per_seq_batch_sample,
        )
        train_loader = create_scGPT_iterator(
            train_data_pt,
            config,
            batch_size=config.batch_size,
            shuffle=False,
            intra_domain_shuffle=True,
            drop_last=False,
        )
        valid_loader = create_scGPT_iterator(
            valid_data_pt,
            config,
            batch_size=config.batch_size,
            shuffle=False,
            intra_domain_shuffle=False,
            drop_last=False,
        )

        train(
            scTNT_model.geneGPT, train_loader, epoch,
            config, vocab_GPT, criterion, criterion_dab, optimizer, scheduler, scaler, logger,
        )

        val_loss, val_mse, val_mre = valid(
            scTNT_model.geneGPT, valid_loader, epoch,
            config, vocab_GPT, criterion, criterion_dab, logger, split="valid",
        )

        # Checkpoints: the current epoch, and the best validation loss so far
        checkpoint = {
            "model_state": scTNT_model.geneGPT.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": epoch,
            "barcodes": list(adata_tr.obs.index),
            "genes": list(adata_tr.var.index),
            "config": config.to_dict(),
        }
        torch.save(checkpoint, save_dir / "scTNT_current_model.pt")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(checkpoint, save_dir / "scTNT_best_model.pt")
            logger.info(f"Best model saved at epoch {epoch} (val_loss={val_loss:.4f})")

        scheduler.step()

    return epoch
