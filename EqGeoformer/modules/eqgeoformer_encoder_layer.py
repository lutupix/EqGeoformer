"""
EqGeoformerEncoderLayer
=====================
Single layer of the dual-stream equivariant EqGeoformer encoder.

Streams
-------
* Scalar invariant stream  h  : [T, B, d_s]  (Transformer convention: seq-first)
* Vector equivariant stream v  : [B, N, d_v, 3]  (batch-first for spatial ops)
  where N = T (number of atoms, CLS excluded when updating v).

Forward pass per layer (following paper Eq. 2–5)
-------------------------------------------------
1. Compute dynamic geometric bias from v  →  [B, H, N, N]
       b_dyn = W_bias( ⟨v_i, v_j⟩ )          (Eq. 2 bias term)
2. Add to static structural bias           →  total_bias  [B, H, T+1, T+1]
3. Multi-head self-attention on h with total_bias
   - need_head_weights=True to get α  [H, B, T+1, T+1]
4. Scalar stream update (Eq. 3):
       Δh_i = Σ_j α_ij u_j   (standard MHA)
   + Residual + LayerNorm + FFN
5. Equivariant vector aggregation (Eq. 4):
       Δv_i = W_vec Σ_j α_ij (v_i - v_j)
            = W_vec ( v_i - Σ_j α_ij v_j )
6. Gated equivariant FFN on v (Eq. 5)
"""

from typing import Optional, Callable

import torch
import torch.nn as nn
from fairseq import utils
from fairseq.modules import LayerNorm
from fairseq.modules.fairseq_dropout import FairseqDropout
from fairseq.modules.quant_noise import quant_noise

from .multihead_attention import MultiheadAttention
from .droppath import DropPath
from .eqgeoformer_layers import GatedEquivariantFFN, EquivariantRMSNorm


class EqGeoformerEncoderLayer(nn.Module):
    """
    Dual-stream equivariant encoder layer.

    Parameters
    ----------
    embedding_dim  : scalar stream hidden dimension (d_s)
    vec_dim        : vector stream channels (d_v), default 256
    ffn_embedding_dim : inner dimension of scalar FFN
    num_attention_heads : H
    dropout / attention_dropout / activation_dropout : regularisation
    sandwich_ln    : pre-LN variant
    droppath_prob  : stochastic depth probability
    """

    def __init__(
        self,
        embedding_dim: int = 768,
        vec_dim: int = 256,
        ffn_embedding_dim: int = 3072,
        num_attention_heads: int = 32,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.1,
        activation_fn: str = "gelu",
        export: bool = False,
        q_noise: float = 0.0,
        qn_block_size: int = 8,
        sandwich_ln: bool = False,
        droppath_prob: float = 0.0,
    ) -> None:
        super().__init__()

        self.embedding_dim = embedding_dim
        self.vec_dim = vec_dim
        self.num_attention_heads = num_attention_heads

        # ----- dropout / droppath -----
        if droppath_prob > 0.0:
            self.dropout_module = DropPath(droppath_prob)
        else:
            self.dropout_module = FairseqDropout(
                dropout, module_name=self.__class__.__name__
            )
        self.activation_dropout_module = FairseqDropout(
            activation_dropout, module_name=self.__class__.__name__
        )

        # ----- scalar self-attention -----
        self.activation_fn = utils.get_activation_fn(activation_fn)
        self.self_attn = MultiheadAttention(
            embedding_dim,
            num_attention_heads,
            dropout=attention_dropout,
            self_attention=True,
            q_noise=q_noise,
            qn_block_size=qn_block_size,
        )
        self.sandwich_ln = sandwich_ln
        self.self_attn_layer_norm = LayerNorm(embedding_dim, export=export)
        self.self_attn_sandwich_layer_norm = (
            LayerNorm(embedding_dim, export=export) if sandwich_ln else None
        )

        # ----- scalar FFN -----
        self.fc1 = quant_noise(
            nn.Linear(embedding_dim, ffn_embedding_dim), q_noise, qn_block_size
        )
        self.fc2 = quant_noise(
            nn.Linear(ffn_embedding_dim, embedding_dim), q_noise, qn_block_size
        )
        self.final_layer_norm = LayerNorm(embedding_dim, export=export)
        self.final_sandwich_layer_norm = (
            LayerNorm(embedding_dim, export=export) if sandwich_ln else None
        )

        # ----- dynamic geometric bias projection -----
        # inner-product of v channels → scalar per head
        # input: [B, N, N, d_v]  →  output: [B, N, N, H]
        self.dyn_bias_proj = nn.Linear(vec_dim, num_attention_heads, bias=True)
        nn.init.zeros_(self.dyn_bias_proj.bias)
        nn.init.xavier_uniform_(self.dyn_bias_proj.weight)

        # ----- vector aggregation projection (Eq. 4: W_vec) -----
        # Applied on channel dimension of aggregated vector differences
        self.W_vec = nn.Linear(vec_dim, vec_dim, bias=False)
        nn.init.xavier_uniform_(self.W_vec.weight)

        # ----- gated equivariant FFN for vector stream -----
        self.eq_ffn = GatedEquivariantFFN(vec_dim)

        # ----- equivariant pre-norm for vector stream -----
        # We use **pre-norm** (LN inside each sublayer block, residual stays
        # un-normalised). EquivariantRMSNorm has three stability patches —
        # large eps, small gain init, learnable gain — that fix the gradient
        # explosion observed with the previous post-norm + naive 1/rms build.
        # Pre-norm location keeps the residual highway clean and preserves
        # un-normalised v at the encoder output, so EquivariantReadout (which
        # reads ||v||_d as a feature) keeps working.
        self.vec_attn_pre_norm = EquivariantRMSNorm(vec_dim)
        self.vec_ffn_pre_norm = EquivariantRMSNorm(vec_dim)

    # ------------------------------------------------------------------
    def _dynamic_bias(
        self,
        v: torch.Tensor,   # [B, N, d_v, 3]
    ) -> torch.Tensor:
        """
        Compute dynamic geometric bias from current vector stream.

        b_ij^{dyn} = φ_d( <v_i^(l), v_j^(l)> )

        inner product: sum over spatial dim (3)
            inner[b,i,j,d] = Σ_c  v[b,i,d,c] * v[b,j,d,c]
        Returns [B, H, N, N]  (H == num_attention_heads, broadcast over N+1 later)
        """
        # v: [B, N, d_v, 3]
        # inner: [B, N, N, d_v]  — compute in float32 to avoid fp16 overflow
        v_f = v.float()
        inner = torch.einsum("b i d c, b j d c -> b i j d", v_f, v_f)  # [B,N,N,d_v]
        b_dyn = self.dyn_bias_proj(inner.to(v.dtype))  # [B, N, N, H]
        b_dyn = b_dyn.permute(0, 3, 1, 2)             # [B, H, N, N]
        return b_dyn

    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,                            # [T+1, B, d_s]  scalar stream
        v: torch.Tensor,                            # [B,   N, d_v, 3]  vector stream
        static_bias: torch.Tensor,                  # [B, H, T+1, T+1]
        self_attn_padding_mask: Optional[torch.Tensor] = None,  # [B, T+1]
        self_attn_mask:         Optional[torch.Tensor] = None,
    ):
        """
        Returns
        -------
        x_out : [T+1, B, d_s]
        v_out : [B,   N, d_v, 3]
        """
        T1, B, _ = x.shape   # T1 = T+1
        N = v.shape[1]        # number of atoms (== T1 - 1)

        # Pre-norm v once for all sublayers that consume v this layer
        # (dynamic bias + attention vector aggregation). Residual updates
        # below are still applied to the un-normalised stream, so the
        # encoder-level residual highway stays clean.
        v_in_attn = self.vec_attn_pre_norm(v)          # [B, N, d_v, 3]

        # -------- 1. Dynamic bias ----------------------------------------
        b_dyn = self._dynamic_bias(v_in_attn)          # [B, H, N, N]

        # Build total_bias by adding dynamic bias to the atom-atom sub-block.
        # Only allocate the [B, H, N, N] sub-block, not a full clone.
        total_bias = static_bias.clone()
        total_bias[:, :, 1:, 1:] = static_bias[:, :, 1:, 1:] + b_dyn

        # -------- 2. Scalar self-attention (Eq. 2–3) ----------------------
        residual = x
        if self.sandwich_ln:
            x = self.self_attn_layer_norm(x)

        x, attn_weights = self.self_attn(
            query=x,
            key=x,
            value=x,
            attn_bias=total_bias,
            key_padding_mask=self_attn_padding_mask,
            need_weights=True,
            need_head_weights=False,  # returns [B, T+1, T+1] (head-averaged)
            attn_mask=self_attn_mask,
        )

        x = self.dropout_module(x)
        if self.sandwich_ln:
            x = self.self_attn_sandwich_layer_norm(x)
        x = residual + x
        if not self.sandwich_ln:
            x = self.self_attn_layer_norm(x)

        # -------- 3. Scalar FFN -------------------------------------------
        residual = x
        if self.sandwich_ln:
            x = self.final_layer_norm(x)
        x = self.activation_fn(self.fc1(x))
        x = self.activation_dropout_module(x)
        x = self.fc2(x)
        x = self.dropout_module(x)
        if self.sandwich_ln:
            x = self.final_sandwich_layer_norm(x)
        x = residual + x
        if not self.sandwich_ln:
            x = self.final_layer_norm(x)

        # -------- 4. Equivariant vector aggregation (Eq. 4) --------------
        # Δv_i = W_vec Σ_j α_ij (v_i - v_j) = W_vec ( v_i - Σ_j α_ij v_j )
        #
        # attn_weights: [B, T+1, T+1] (head-averaged) or [H, B, T+1, T+1] (per-head)
        if attn_weights.dim() == 4:
            # Per-head weights from visualization hooks: average over heads
            alpha_avg = attn_weights.mean(dim=0)[:, 1:, 1:].to(v.dtype)
        else:
            alpha_avg = attn_weights[:, 1:, 1:].to(v.dtype)  # [B, N, N]

        # Attention-weighted sum of neighbour vectors: Σ_j α_ij v_j
        # Use the pre-normed v_in_attn so the aggregation magnitude is bounded;
        # the residual addition below still uses the un-normalised v.
        # v_in_attn: [B, N, d_v, 3], alpha_avg: [B, N, N]
        v_bar = torch.einsum(
            "b i j, b j d c -> b i d c", alpha_avg, v_in_attn
        )                                            # [B, N, d_v, 3]

        # Vector difference aggregation: v_i - Σ_j α_ij v_j   (on pre-normed stream)
        v_diff = v_in_attn - v_bar                   # [B, N, d_v, 3]

        # W_vec linear transform on channel dimension (equivariant: acts on d_v, not on 3)
        # v_diff: [B, N, d_v, 3] → permute to [B, N, 3, d_v] → Linear → permute back
        delta_v = self.W_vec(v_diff.permute(0, 1, 3, 2)).permute(0, 1, 3, 2)
        # delta_v: [B, N, d_v, 3]

        # Residual 1: attention aggregation (Eq. 4) — on un-normalised stream
        v = v + delta_v                              # [B, N, d_v, 3]

        # -------- 5. Gated equivariant FFN (Eq. 5) -----------------------
        # Pre-norm before FFN; residual on un-normalised stream.
        v = v + self.eq_ffn.delta(self.vec_ffn_pre_norm(v))  # [B, N, d_v, 3]

        return x, v
