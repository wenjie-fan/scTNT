"""The scTNT model: the autoencoder geneGPT and the forecaster cellGPT over the cell latents."""
from GPT_model import GPT

import torch
import torch.nn as nn

from scgpt.model import TransformerModel, MVCDecoder

from torch.distributions import Bernoulli

from typing import Optional


class scTNT(nn.Module):
    """
    scTNT architecture:
    the autoencoder geneGPT (the scGPT encoder with its MVC decoder) and
    the forecaster cellGPT (a GPT over the cell latents with rotary positions at the pseudotime bins).
    """
    def __init__(self, config, vocab, zero_init_residual=True, backbone="gpt", freeze_context_decoder=True):
        super(scTNT, self).__init__()
        self.config = config
        self.vocab = vocab
        self.zero_init_residual = zero_init_residual
        self.backbone = backbone
        self.freeze_context_decoder = freeze_context_decoder

        # geneGPT: the scGPT encoder with its MVC decoder
        self.geneGPT = TransformerModel(
            ntoken = config.ntoken,
            d_model = config.embsize,
            nhead = config.nheads,
            d_hid = config.d_hid,
            nlayers = config.nlayers,
            vocab = vocab,
            dropout = config.dropout_scGPT,
            pad_token = config.pad_token,
            pad_value = config.pad_value,
            do_mvc = config.GEPC,
            do_dab = config.do_dab,
            use_batch_labels = config.use_batch_labels,
            num_batch_labels = config.num_batch_types,
            domain_spec_batchnorm = config.DSBN,
            input_emb_style = config.input_emb_style,
            n_input_bins = config.n_bins,
            cell_emb_style = "cls",
            mvc_decoder_style = "inner product",
            ecs_threshold = config.ecs_thres,
            explicit_zero_prob = config.explicit_zero_prob,
            use_fast_transformer = config.fast_transformer,
            pre_norm = config.pre_norm,
        )

        self.context_decoder = MVCDecoder(
            d_model = config.embsize,
            explicit_zero_prob = config.explicit_zero_prob,
            use_batch_labels = config.use_batch_labels,
        )

        # cellGPT: the forecaster over the cell latents
        if backbone != "gpt":
            raise ValueError(f"Backbone {backbone} not recognized. This release provides only 'gpt'.")
        self.cellGPT = GPT(self.config, zero_init_residual=zero_init_residual)

        if self.freeze_context_decoder:
            for p in self.context_decoder.parameters():
                p.requires_grad = False
            self.context_decoder.eval()


    def scGPT_decode(self, reps, gene_ids, batch_labels, do_sample=False):
        """Decode latents (B, T, D) to expression through the context decoder."""
        b, t, _ = reps.size()
        gene_ids_flat = gene_ids.reshape(b * t, -1).long()
        batch_labels_flat = batch_labels.reshape(b * t) # (b*t)
        reps_to_decode = reps.reshape(b * t, -1)
        batch_embs = None
        with torch.no_grad():
            gene_token_embs = self.geneGPT.encoder(gene_ids_flat)
            if self.geneGPT.use_batch_labels:
                batch_embs = self.geneGPT.batch_encoder(batch_labels_flat)
        mvc_input = reps_to_decode if batch_embs is None else  torch.cat([reps_to_decode, batch_embs], dim=1)
        mvc_output = self.context_decoder(mvc_input, gene_token_embs)
        if self.geneGPT.explicit_zero_prob and do_sample:
            bernoulli = Bernoulli(probs=mvc_output["zero_probs"])
            mvc_output["output"] = bernoulli.sample() * mvc_output["pred"]
        else:
            mvc_output["output"] = mvc_output["pred"]  # (batch, seq_len)
        return mvc_output


    def scGPT_encode(self, gene_ids, values, batch_labels):
        """Encode binned expression (B, T, G) with the frozen geneGPT."""
        b, t, _ = values.size()
        gene_ids_flat = gene_ids.reshape(b * t, -1).long()
        values_flat = values.reshape(b * t, -1)
        batch_labels_flat = batch_labels.reshape(b * t) # (b*t)

        src_key_padding_mask_flat = gene_ids_flat.eq(self.vocab[self.config.pad_token]) # True at pad tokens
        geneGPT_output_dict = self.geneGPT(
            gene_ids_flat,
            values_flat,
            src_key_padding_mask_flat,
            batch_labels = batch_labels_flat if self.config.DSBN else None,
            MVC = self.config.GEPC,
            ECS = self.config.ecs_thres > 0,
        )
        latent_emb = geneGPT_output_dict['cell_emb']
        obs_recon = geneGPT_output_dict['mvc_output']
        output = {
            "latent_emb": latent_emb,
            "obs_recon": obs_recon,
        }
        return output


    def forward(
        self,
        gene_ids,
        values,
        batch_labels,
        track_enc_grad: bool = False,
        pos_ids: Optional[torch.Tensor] = None,
        pad_mask: Optional[torch.Tensor] = None,
    ):
        """
        Encode every cell, run cellGPT over the sequence, decode through the contextualized embeddings.

        gene_ids and values: (B, T, G) gene IDs and binned expression
        batch_labels: (B, T)
        pos_ids: (B, T) pseudotime bins for the rotary positions
        pad_mask: (B, T), 1 where a cell is valid
        track_enc_grad: True keeps gradients through geneGPT

        Returns the contextualized latents, their decoded expression, geneGPT's own reconstruction and the cell latents.
        """
        b, t, _ = values.size()

        # Encode with geneGPT
        enc_grad = torch.enable_grad() if track_enc_grad else torch.no_grad()
        with enc_grad:
            encode_dict = self.scGPT_encode(gene_ids, values, batch_labels)
            x = encode_dict['latent_emb'].reshape(b, t, -1).contiguous() # (B, T, C)

        # cellGPT over the sequence
        context_hids = self.cellGPT(x, pos_ids=pos_ids, pad_mask=pad_mask) # (B, T, C)

        # Decode the contextualized latents
        context_mvc = self.scGPT_decode(context_hids, gene_ids, batch_labels, do_sample=False)

        output = {
            "context_hids": context_hids,
            "context_recon": context_mvc['output'].reshape(b, t, -1),
            "obs_recon": encode_dict['obs_recon'].reshape(b, t, -1),
            "latent_emb": encode_dict['latent_emb'].reshape(b, t, -1)
        }
        return output


    def forward_generation(
        self,
        gene_ids,
        values,
        batch_labels,
        pos_ids,
        target_pos,
        z_mask,
        pad_mask=None,
    ):
        """
        Forecast from raw context cells: encode with the frozen geneGPT, then forward_generation_from_latents.

        gene_ids and values: (B, W, G) unmasked context cells
        batch_labels and pos_ids: (B, W)
        target_pos: (B,) the target pseudotime bin
        z_mask: (D,) the query embedding
        pad_mask: (B, W), 1 where a context cell is valid
        """
        b, w, _ = values.size()

        # Context latents from the frozen geneGPT
        with torch.no_grad():
            encode_dict = self.scGPT_encode(gene_ids, values, batch_labels)
            x_ctx = encode_dict['latent_emb'].reshape(b, w, -1)  # (B, W, D)

        return self.forward_generation_from_latents(
            x_ctx, pos_ids, target_pos, z_mask, pad_mask=pad_mask
        )


    def forward_generation_from_latents(
        self,
        x_ctx,
        pos_ids,
        target_pos,
        z_mask,
        pad_mask=None,
    ):
        """Forecast from precomputed context latents x_ctx (B, W, D)."""
        b, _, _ = x_ctx.size()

        z_query = z_mask.unsqueeze(0).unsqueeze(0).expand(b, 1, -1)  # (B, 1, D)
        x = torch.cat([x_ctx, z_query], dim=1)  # (B, W+1, D)

        target_pos_col = target_pos.unsqueeze(1)  # (B, 1)
        pos_ids_full = torch.cat([pos_ids, target_pos_col], dim=1)  # (B, W+1)

        # The query position is always valid
        if pad_mask is not None:
            query_valid = torch.ones(b, 1, dtype=pad_mask.dtype, device=pad_mask.device)
            pad_mask_full = torch.cat([pad_mask, query_valid], dim=1)  # (B, W+1)
        else:
            pad_mask_full = None

        context_hids = self.cellGPT(x, pos_ids=pos_ids_full, pad_mask=pad_mask_full)  # (B, W+1, D)

        # The query is the last position
        query_hid = context_hids[:, -1, :]  # (B, D)

        # tau drives the variance schedule of the generation head
        tau = target_pos.float()  # (B,)

        return {
            'query_hid': query_hid,
            'tau': tau,
            'latent_emb': x_ctx,
        }
