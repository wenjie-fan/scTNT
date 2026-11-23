"""
All settings: the scGPT autoencoder, its pretraining and tokenization, cellGPT and the generation head.
`seed_everything` seeds Python, NumPy and torch.
"""
import torch
import numpy as np
import random

from typing import Optional


class Config:
    def __init__(self):
        # ===========================
        # General
        # ===========================
        self.dataset_name: Optional[str] = None
        self.seed = 42
        self.device = self._select_device()

        # ===========================
        # Pretrain (scGPT stage)
        # ===========================
        self.pretrain_lr = 1e-3
        self.pretrain_epochs = 1000
        self.log_interval = 100
        self.batch_size = 32
        self.amp = True  # False for strict reproducibility

        # ===========================
        # scGPT tokenization
        # ===========================
        self.pad_token = "<pad>"
        self.mask_value = -1
        self.pad_value = -2
        self.n_hvg = 2000
        self.ntoken: Optional[int] = None
        self.n_bins = 51
        self.input_emb_style: Optional[str] = 'continuous'
        self.mask_ratio = 0.4
        self.per_seq_batch_sample = True

        # ===========================
        # scGPT model architecture
        # ===========================
        self.nlayers = 2
        self.nheads = 2
        self.embsize = 64
        self.d_hid = 64
        self.pre_norm = False
        self.fast_transformer = False
        self.use_batch_labels = True
        self.DSBN = True
        self.do_dab = True
        self.dab_weight = 0.0  # Weight of the domain-adversarial batch loss; 0.0 switches it off
        self.explicit_zero_prob = False
        self.GEPC = True
        self.ecs_thres = 0.0

        # ===========================
        # Dropout
        # ===========================
        self.dropout_scGPT = 0.2
        self.dropout_embed = 0.0
        self.dropout_attn_prob = 0.3
        self.dropout_attn_proj_prob = 0.3
        self.dropout_mlp_proj = 0.3

        # ===========================
        # cellGPT (context adapter)
        # ===========================
        self.cyto_block_size = 10
        self.cyto_n_layer = 2
        self.cyto_n_head = 2
        self.cyto_n_embd = self.embsize
        self.cyto_bias = True

        # ===========================
        # Generation
        # ===========================
        self.gen_n_components = 2          # Mixture components K
        self.gen_hidden_dim = 256          # Hidden width of the head's mean network
        self.gen_sigma_decay = 0.1         # Decay rate of the variance schedule
        self.gen_lr = 1e-4
        self.gen_weight_decay = 1e-3
        self.gen_batch_size = 128
        self.gen_epochs = 5000
        # Context cells before the target, set in the notebooks; the paper's W also counts the target
        self.gen_context_size = 10

    @staticmethod
    def _select_device():
        """Pick the GPU with the most free memory, or fall back to CPU."""
        if not torch.cuda.is_available():
            return 'cpu'
        n = torch.cuda.device_count()
        if n == 1:
            return 'cuda:0'
        best, best_free = 0, 0
        for i in range(n):
            free, _ = torch.cuda.mem_get_info(i)
            if free > best_free:
                best, best_free = i, free
        return f'cuda:{best}'

    def to_dict(self):
        return {
            attr: getattr(self, attr) for attr in dir(self)
            if not callable(getattr(self, attr)) and not attr.startswith("__")
        }


def seed_everything(seed: int):
    """Seed Python, NumPy and torch, and request deterministic torch algorithms."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


if __name__ == '__main__':
    config = Config()
    print(f"Device: {config.device}")
