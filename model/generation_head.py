"""The mixture-of-Gaussians generation head over the latent space, its negative log-likelihood, and two helpers. """

import math
import torch
import torch.nn as nn
from torch.nn import functional as F
from typing import Optional


class MoGGenerationHead(nn.Module):
    """
    Mixture of K isotropic Gaussians in the latent space, predicted from the query hidden state h_query (B, D).

    Forward returns the component means mu (B, K, D), the mixing weights pi (B, K) and the variance sigma2 (B,).
    """

    def __init__(self, d_model: int, n_components: int = 2, hidden_dim: int = 128,
                 sigma_decay: float = 0.1,
                 z_mask_init: Optional[torch.Tensor] = None,
                 trainable_z_mask: bool = True):
        super().__init__()
        self.K = n_components
        self.D = d_model
        self.sigma_decay = sigma_decay  # Decay rate of the variance schedule

        # Means: D -> hidden -> K*D
        self.mu_head = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_components * d_model),
        )

        # Mixing weights: D -> K
        self.pi_head = nn.Linear(d_model, n_components)

        # Learnable log-variance at tau = 0
        self.log_sigma2_0 = nn.Parameter(torch.tensor(0.0))

        # The query embedding, from geneGPT's encoding of a fully masked cell when given
        if z_mask_init is not None:
            self.z_mask = nn.Parameter(z_mask_init.detach().clone(),
                                       requires_grad=trainable_z_mask)
        else:
            self.z_mask = nn.Parameter(torch.zeros(d_model),
                                       requires_grad=trainable_z_mask)

    def set_z_mask_trainable(self, trainable: bool):
        self.z_mask.requires_grad = trainable

    def forward(self, h_query, tau_target):
        """The mixture per query: mu (B, K, D), pi (B, K) and sigma2 (B,) at the target pseudotime tau_target (B,)."""
        B, D = h_query.shape

        mu = self.mu_head(h_query).view(B, self.K, D)       # (B, K, D)
        pi = F.softmax(self.pi_head(h_query), dim=-1)        # (B, K)
        sigma2 = torch.exp(self.log_sigma2_0) * torch.exp(-self.sigma_decay * tau_target)  # (B,)

        return {'mu': mu, 'pi': pi, 'sigma2': sigma2}


def mog_nll_loss(z_target, mu, pi, sigma2, reduce='mean'):
    """
    Negative log-likelihood of z_target (B, D) under the mixture, -log sum_k pi_k N(z | mu_k, sigma2 I), by log-sum-exp.
    """
    _, _, D = mu.shape

    z = z_target.unsqueeze(1)  # (B, 1, D)

    # Squared distances to the component means
    sq_dist = ((z - mu) ** 2).sum(dim=-1)  # (B, K)

    # log N(z | mu_k, sigma2 I) = -D/2 log(2 pi) - D/2 log(sigma2) - sq_dist / (2 sigma2)
    sigma2_expanded = sigma2.unsqueeze(1)  # (B, 1)
    log_gauss = -0.5 * D * math.log(2 * math.pi) \
                - 0.5 * D * torch.log(sigma2_expanded) \
                - sq_dist / (2.0 * sigma2_expanded)  # (B, K)

    # log sum_k pi_k N_k by log-sum-exp
    log_pi = torch.log(pi + 1e-12)  # (B, K)
    log_mix = torch.logsumexp(log_pi + log_gauss, dim=-1)  # (B,)

    nll = -log_mix  # (B,)

    if reduce == 'mean':
        return nll.mean()
    elif reduce == 'sum':
        return nll.sum()
    else:
        return nll


@torch.no_grad()
def precompute_latents(model, gen_data, batch_size=32):
    """
    The geneGPT latents (N, D) of every cell in gen_data, unmasked, in batches.

    gen_data: 'gene_ids' (N, G), 'values' (N, G) and 'batch_labels' (N,).
    """
    was_training = model.geneGPT.training
    model.geneGPT.eval()
    N = gen_data['gene_ids'].shape[0]
    outs = []
    for i in range(0, N, batch_size):
        gi = gen_data['gene_ids'][i:i+batch_size].unsqueeze(1)      # (b, 1, G)
        vv = gen_data['values'][i:i+batch_size].unsqueeze(1)         # (b, 1, G)
        bl = gen_data['batch_labels'][i:i+batch_size].unsqueeze(1)   # (b, 1)
        enc = model.scGPT_encode(gi, vv, bl)
        latent = enc['latent_emb']                                    # (b*1, D) or (b, 1, D)
        outs.append(latent.reshape(-1, latent.shape[-1]))             # (b, D)
    if was_training:
        model.geneGPT.train()
    return torch.cat(outs, dim=0).detach()  # (N, D)


@torch.no_grad()
def compute_z_mask(model, gene_ids_single, batch_label_single, mask_value=-1):
    """
    The query embedding z_mask (D,): geneGPT's latent for a cell whose every value is masked.

    gene_ids_single: (G,) or (1, G) gene IDs of one cell; batch_label_single: a scalar or (1,).
    """
    device = next(model.geneGPT.parameters()).device

    if gene_ids_single.dim() == 1:
        gene_ids_single = gene_ids_single.unsqueeze(0)  # (1, G)
    G = gene_ids_single.shape[1]

    # Every position masked
    values = torch.full((1, G), mask_value, dtype=torch.float, device=device)

    if not isinstance(batch_label_single, torch.Tensor):
        batch_label_single = torch.tensor([batch_label_single], device=device)
    if batch_label_single.dim() == 0:
        batch_label_single = batch_label_single.unsqueeze(0)

    # scGPT_encode takes (B, T, G): one cell as B = 1, T = 1
    gene_ids = gene_ids_single.unsqueeze(0).to(device)     # (1, 1, G)
    values = values.unsqueeze(0)                            # (1, 1, G)
    batch_labels = batch_label_single.unsqueeze(0).to(device)  # (1, 1)

    was_training = model.geneGPT.training
    model.geneGPT.eval()
    encode_dict = model.scGPT_encode(gene_ids, values, batch_labels)
    if was_training:
        model.geneGPT.train()
    z_mask = encode_dict['latent_emb'].reshape(-1)  # (D,)
    return z_mask.detach()
