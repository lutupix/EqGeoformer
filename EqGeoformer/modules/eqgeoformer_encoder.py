"""
EqGeoformerEncoder
================
Full dual-stream equivariant encoder.

Architecture
------------
* Input encoding
  - Scalar stream  h^(0) : AtomFeature + (Molecule3DBias edge features)
  - Vector stream  v^(0) : VectorStreamInit
* Static attention biases: MoleculeAttnBias + Molecule3DBias (Gaussian dist bias)
* L layers of EqGeoformerEncoderLayer
* Outputs  (inner_states, v_final)

The class mirrors TransformerMEncoder but adds the vector stream and
dynamic geometric bias from EqGeoformer.
"""

from typing import Optional, Tuple, List

import numpy as np
import torch
import torch.nn as nn
from fairseq.modules import FairseqDropout, LayerDropModuleList, LayerNorm
from fairseq.modules.quant_noise import quant_noise as apply_quant_noise_

from .multihead_attention import MultiheadAttention
from .transformer_m_layers import AtomFeature, MoleculeAttnBias, Molecule3DBias
from .eqgeoformer_layers import VectorStreamInit, EquivariantRMSNorm
from .eqgeoformer_encoder_layer import EqGeoformerEncoderLayer


def _init_params(module):
    def normal_(data):
        data.copy_(data.cpu().normal_(mean=0.0, std=0.02).to(data.device))

    if isinstance(module, nn.Linear):
        normal_(module.weight.data)
        if module.bias is not None:
            module.bias.data.zero_()
    if isinstance(module, nn.Embedding):
        normal_(module.weight.data)
        if module.padding_idx is not None:
            module.weight.data[module.padding_idx].zero_()
    if isinstance(module, MultiheadAttention):
        normal_(module.q_proj.weight.data)
        normal_(module.k_proj.weight.data)
        normal_(module.v_proj.weight.data)


class EqGeoformerEncoder(nn.Module):
    """
    Geometry-enhanced equivariant graph Transformer encoder.

    Parameters (subset)
    -------------------
    vec_dim      : vector stream channels d_v (default 256, so 3*d_v == d_s)
    num_rbf      : Gaussian RBF basis size for vector stream initialisation
    add_3d       : whether to use 3-D Gaussian distance bias (should be True)
    mode_prob    : training-time 2D/3D mode sampling "p_both,p_2d,p_3d"
    """

    def __init__(
        self,
        num_atoms: int,
        num_in_degree: int,
        num_out_degree: int,
        num_edges: int,
        num_spatial: int,
        num_edge_dis: int,
        edge_type: str,
        multi_hop_max_dist: int,
        num_encoder_layers: int = 12,
        embedding_dim: int = 768,
        ffn_embedding_dim: int = 3072,
        num_attention_heads: int = 32,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.1,
        layerdrop: float = 0.0,
        encoder_normalize_before: bool = False,
        apply_init: bool = False,
        activation_fn: str = "gelu",
        export: bool = False,
        q_noise: float = 0.0,
        qn_block_size: int = 8,
        sandwich_ln: bool = False,
        droppath_prob: float = 0.0,
        add_3d: bool = True,
        num_3d_bias_kernel: int = 128,
        no_2d: bool = False,
        mode_prob: str = "0.2,0.2,0.6",
        # EqGeoformer-specific
        vec_dim: int = 0,          # 0 → default 256
        num_rbf: int = 64,
        r_max: float = 10.0,
    ) -> None:
        super().__init__()

        self.embedding_dim = embedding_dim
        self.apply_init    = apply_init

        # d_v = 256 by default (so that 3 * d_v == 768 == d_s)
        self.vec_dim = vec_dim if vec_dim > 0 else 256

        # Mode sampling probabilities
        try:
            probs = [float(p) for p in mode_prob.split(",")]
            assert len(probs) == 3 and abs(sum(probs) - 1.0) < 1e-4
        except Exception:
            probs = [0.2, 0.2, 0.6]
        self.mode_prob = probs

        # ---- dropout ----
        self.dropout_module = FairseqDropout(
            dropout, module_name=self.__class__.__name__
        )

        # ---- static bias modules (fully reused from Transformer-M) ----
        self.atom_feature = AtomFeature(
            num_heads=num_attention_heads,
            num_atoms=num_atoms,
            num_in_degree=num_in_degree,
            num_out_degree=num_out_degree,
            hidden_dim=embedding_dim,
            n_layers=num_encoder_layers,
            no_2d=no_2d,
        )
        self.molecule_attn_bias = MoleculeAttnBias(
            num_heads=num_attention_heads,
            num_atoms=num_atoms,
            num_edges=num_edges,
            num_spatial=num_spatial,
            num_edge_dis=num_edge_dis,
            edge_type=edge_type,
            multi_hop_max_dist=multi_hop_max_dist,
            hidden_dim=embedding_dim,
            n_layers=num_encoder_layers,
            no_2d=no_2d,
        )
        self.molecule_3d_bias = (
            Molecule3DBias(
                num_heads=num_attention_heads,
                num_edges=num_edges,
                n_layers=num_encoder_layers,
                embed_dim=embedding_dim,
                num_kernel=num_3d_bias_kernel,
                no_share_rpe=False,
            )
            if add_3d
            else None
        )

        # ---- vector stream initialisation ----
        self.vec_init = VectorStreamInit(
            d_v=self.vec_dim,
            num_rbf=num_rbf,
            r_max=r_max,
        )

        # ---- optional input projection / norm ----
        self.quant_noise = (
            apply_quant_noise_(
                nn.Linear(embedding_dim, embedding_dim, bias=False),
                q_noise, qn_block_size,
            )
            if q_noise > 0
            else None
        )
        self.emb_layer_norm = (
            LayerNorm(embedding_dim, export=export)
            if encoder_normalize_before
            else None
        )

        # ---- encoder layers ----
        if layerdrop > 0.0:
            self.layers = LayerDropModuleList(p=layerdrop)
        else:
            self.layers = nn.ModuleList([])

        droppath_probs = [
            x.item()
            for x in torch.linspace(0, droppath_prob, num_encoder_layers)
        ]

        self.layers.extend(
            [
                EqGeoformerEncoderLayer(
                    embedding_dim=embedding_dim,
                    vec_dim=self.vec_dim,
                    ffn_embedding_dim=ffn_embedding_dim,
                    num_attention_heads=num_attention_heads,
                    dropout=self.dropout_module.p,
                    attention_dropout=attention_dropout,
                    activation_dropout=activation_dropout,
                    activation_fn=activation_fn,
                    export=export,
                    q_noise=q_noise,
                    qn_block_size=qn_block_size,
                    sandwich_ln=sandwich_ln,
                    droppath_prob=droppath_probs[i],
                )
                for i in range(num_encoder_layers)
            ]
        )

        # Final equivariant norm before downstream heads/readout — standard
        # pre-norm transformer pattern (cf. GPT-2 ln_f). Caps the magnitude of
        # the residual vector stream that the readout / pretraining heads see,
        # without altering the per-layer residual highway above.
        self.vec_final_norm = EquivariantRMSNorm(self.vec_dim)

        if self.apply_init:
            self.apply(_init_params)

    # ------------------------------------------------------------------
    def forward(
        self,
        batched_data,
        perturb: Optional[torch.Tensor] = None,
        last_state_only: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Returns
        -------
        inner_states : list of [T+1, B, d_s] tensors (one per layer + input)
        v_final      : [B, N, d_v, 3]  final vector equivariant stream
        """
        data_x = batched_data["x"]
        n_mol, n_atom = data_x.size()[:2]

        # Padding mask: True where atom is padding
        padding_mask = data_x[:, :, 0].eq(0)                 # [B, N]
        padding_mask_cls = torch.zeros(
            n_mol, 1, device=padding_mask.device, dtype=padding_mask.dtype
        )
        padding_mask_full = torch.cat(
            (padding_mask_cls, padding_mask), dim=1
        )                                                     # [B, N+1]

        # ---- Mode sampling (training only) ----
        mask_2d = mask_3d = None
        if self.training:
            mask_dict = {0: [1, 1], 1: [1, 0], 2: [0, 1]}
            mask_choice = np.random.choice(
                np.arange(3), n_mol, p=self.mode_prob
            )
            mask = torch.tensor(
                [mask_dict[i] for i in mask_choice]
            ).to(batched_data["pos"])
            mask_2d = mask[:, 0]
            mask_3d = mask[:, 1]

        # ---- Scalar stream init ----
        x = self.atom_feature(batched_data, mask_2d=mask_2d)  # [B, N+1, d_s]
        if perturb is not None:
            x[:, 1:, :] += perturb

        # ---- Static attention biases ----
        static_bias = self.molecule_attn_bias(
            batched_data, mask_2d=mask_2d
        )                                                     # [B, H, N+1, N+1]

        has_3d = (
            self.molecule_3d_bias is not None
            and not (batched_data["pos"] == 0).all()
        )
        if has_3d:
            attn_bias_3d, merged_edge_features, _delta_pos = (
                self.molecule_3d_bias(batched_data)
            )
            if mask_3d is not None:
                merged_edge_features = merged_edge_features * mask_3d[:, None, None]
                attn_bias_3d = attn_bias_3d.masked_fill_(
                    (
                        (attn_bias_3d != float("-inf"))
                        * (1 - mask_3d[:, None, None, None])
                    ).bool(),
                    0.0,
                )
            static_bias[:, :, 1:, 1:] = static_bias[:, :, 1:, 1:] + attn_bias_3d
            x[:, 1:, :] = x[:, 1:, :] + merged_edge_features * 0.01

        # ---- Input transforms ----
        if self.quant_noise is not None:
            x = self.quant_noise(x)
        if self.emb_layer_norm is not None:
            x = self.emb_layer_norm(x)
        x = self.dropout_module(x)

        # ---- Vector stream init ----
        # Only initialise if 3-D positions are available
        if has_3d:
            v = self.vec_init(
                batched_data["pos"], padding_mask
            )                                                 # [B, N, d_v, 3]
        else:
            # Fall back: zero vector stream (model degrades to scalar-only)
            v = x.new_zeros(n_mol, n_atom, self.vec_dim, 3)

        # ---- Sequence-first for Transformer ----
        x = x.transpose(0, 1)                                # [N+1, B, d_s]

        inner_states: List[torch.Tensor] = []
        if not last_state_only:
            inner_states.append(x)

        # ---- Layer loop ----
        for layer in self.layers:
            x, v = layer(
                x=x,
                v=v,
                static_bias=static_bias,
                self_attn_padding_mask=padding_mask_full,
                self_attn_mask=attn_mask,
            )
            if not last_state_only:
                inner_states.append(x)

        if last_state_only:
            inner_states = [x]

        # Final equivariant norm before exposing v to downstream heads.
        v = self.vec_final_norm(v)

        return inner_states, v
