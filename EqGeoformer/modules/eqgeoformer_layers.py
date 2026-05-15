"""
EqGeoformer-specific modules:
  - VectorStreamInit   : initialise the SO(3)-equivariant vector stream from 3-D coordinates
  - GatedEquivariantFFN: equivariant feed-forward layer with gate derived from vector norms
  - EquivariantReadout : bridge vector stream into scalar stream for prediction heads
  - MaskPredHead       : atom-type classification head for 2-D mask-then-predict pre-training
  - CoordDenoiseHead   : coordinate denoising head for 3-D pre-training
  - CrossViewContrastiveHead : chemical-geometric cross-view InfoNCE head

Design notes
------------
* Vector stream shape throughout: [B, N, d_v, 3]
  d_v = 256 by default, so that 3 * d_v = 768 = d_s (scalar-vector capacity parity).
* Equivariance is maintained by:
  - Using only relative displacements (not absolute positions) for initialisation.
  - Gating vectors with their own norms (rotation-invariant scalars).
  - Inner-product dynamic bias (rotation-invariant).
  - Vector aggregation via attention-weighted vector differences (Eq. 4).
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Helper: Equivariant RMS normalization for vector stream
# ---------------------------------------------------------------------------

class EquivariantRMSNorm(nn.Module):
    """
    Channel-mean RMS normalization for the equivariant vector stream.

    For v of shape [B, N, d_v, 3]:
        rms_i  = sqrt( mean_d( ||v_{i,d}||^2 ) + eps )    scalar per atom (rotation-invariant)
        v_norm = v / rms_i                                 unit channel-mean RMS
        out    = gain * v_norm                             learnable per-channel scale

    Equivariance: rms_i depends only on norms, so it is rotation-invariant;
    scaling by 1/rms_i preserves direction; gain acts on the channel axis,
    not the spatial 3-axis. Hence Norm(R v) = R Norm(v). ✓

    Stability patches relative to a naive 1/rms norm
    -------------------------------------------------
    1. ``eps = 1e-2`` inside the sqrt: caps 1/rms gradient when ||v|| is tiny
       at initialisation. With v ~ 0.05, rms ≈ sqrt(2.5e-3 + 1e-2) ≈ 0.11,
       1/rms ≈ 9, finite gradient. As v grows, eps becomes negligible.
    2. ``gain_init = 0.1`` (instead of the standard 1.0): keeps the initial
       output magnitude close to the un-normalised input (v_norm has unit RMS,
       so gain=0.1 * v_norm matches v of magnitude ~0.1) — avoids shocking
       downstream modules (especially the dynamic geometric bias which uses
       <v_i, v_j>, sensitive to magnitude jumps).
    3. Used as **pre-norm** at the encoder-layer level (see EqGeoformerEncoderLayer):
       the residual stream stays un-normalised, only sublayer inputs are
       normalised — keeping the gradient highway clean and EquivariantReadout
       compatible (it relies on un-normalised ||v|| as a feature).
    """

    def __init__(self, d_v: int, eps: float = 1e-2, gain_init: float = 0.1):
        super().__init__()
        self.eps = eps
        # Learnable per-channel gain. Init small so that Norm(v) ≈ v at the
        # start of training; gain can grow during optimisation if useful.
        self.gain = nn.Parameter(torch.full((d_v,), gain_init))

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        # v: [B, N, d_v, 3]
        v_sq = v.float().pow(2).sum(dim=-1)                              # [B, N, d_v]
        rms = (v_sq.mean(dim=-1, keepdim=True) + self.eps).sqrt()        # [B, N, 1]
        v_normed = v / rms.unsqueeze(-1).to(v.dtype)                     # [B, N, d_v, 3]
        return v_normed * self.gain.view(1, 1, -1, 1)


# ---------------------------------------------------------------------------
# Helper: tiny Gaussian RBF layer (same spirit as GaussianLayer in
# transformer_m_layers.py, but simplified for the vector stream)
# ---------------------------------------------------------------------------

class GaussianRBF(nn.Module):
    """Expand scalar distances into a fixed Gaussian radial basis."""

    def __init__(self, num_rbf: int = 64, r_max: float = 10.0):
        super().__init__()
        # Fixed (non-learnable) centres and widths
        centers = torch.linspace(0.0, r_max, num_rbf)          # [K]
        width   = (r_max / num_rbf) * torch.ones(num_rbf)       # [K]
        self.register_buffer("centers", centers)
        self.register_buffer("width",   width)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        """
        dist : [...] (any shape, non-negative scalars)
        return: [..., K]
        """
        dist = dist.unsqueeze(-1)                          # [..., 1]
        return torch.exp(
            -0.5 * ((dist - self.centers) / (self.width + 1e-6)) ** 2
        )


# ---------------------------------------------------------------------------
# 1.  VectorStreamInit
# ---------------------------------------------------------------------------

class VectorStreamInit(nn.Module):
    """
    Initialise the vector equivariant stream v^(0) from 3-D atomic coordinates.

    For each atom i:
        v_i^(0) = Σ_j  φ_r(r_ij) ⊗ d̂_ij

    where
        d̂_ij = (r_i - r_j) / (||r_i - r_j|| + ε)   unit direction  [B,N,N,3]
        φ_r   = GaussianRBF → Linear                  radial features [B,N,N,d_v]
        ⊗      outer product  →  [B,N,d_v,3]  after summing over j

    Equivariance: rotating all positions by Q ∈ SO(3) rotates each d̂_ij by Q,
    so v_i^(0) → Q v_i^(0) (all channels simultaneously). ✓
    """

    def __init__(self, d_v: int, num_rbf: int = 64, r_max: float = 10.0):
        super().__init__()
        self.d_v = d_v
        self.rbf = GaussianRBF(num_rbf=num_rbf, r_max=r_max)
        self.proj = nn.Linear(num_rbf, d_v, bias=False)
        nn.init.xavier_uniform_(self.proj.weight)

    def forward(
        self,
        pos: torch.Tensor,            # [B, N, 3]
        padding_mask: torch.Tensor,   # [B, N]  True where padding
    ) -> torch.Tensor:
        """Return v^(0) of shape [B, N, d_v, 3]."""
        B, N, _ = pos.shape

        # Pairwise displacements and distances
        d_ij = pos.unsqueeze(2) - pos.unsqueeze(1)          # [B, N, N, 3]
        r_ij = d_ij.float().norm(dim=-1, keepdim=False).to(d_ij.dtype)  # [B, N, N]

        # Unit direction vectors (zero for self-pairs and padding pairs)
        d_hat = d_ij / (r_ij.unsqueeze(-1) + 1e-6)          # [B, N, N, 3]

        # Zero out padding atoms
        atom_mask = (~padding_mask).to(pos.dtype)            # [B, N]  1=real
        pair_mask = (atom_mask.unsqueeze(2) *
                     atom_mask.unsqueeze(1))                 # [B, N, N]
        d_hat = d_hat * pair_mask.unsqueeze(-1)

        # Radial features: [B, N, N, num_rbf] → [B, N, N, d_v]
        rbf_features = self.rbf(r_ij)                        # [B, N, N, num_rbf]
        phi = self.proj(rbf_features)                        # [B, N, N, d_v]
        phi = phi * pair_mask.unsqueeze(-1)

        # Outer-product and sum over neighbours j:
        # phi[B,N,N,d_v] and d_hat[B,N,N,3]  →  [B,N,N,d_v,3]  →  sum_j → [B,N,d_v,3]
        v0 = (phi.unsqueeze(-1) * d_hat.unsqueeze(-2)).sum(dim=2)  # [B, N, d_v, 3]

        return v0


# ---------------------------------------------------------------------------
# 2.  GatedEquivariantFFN
# ---------------------------------------------------------------------------

class GatedEquivariantFFN(nn.Module):
    """
    Gated equivariant feed-forward layer for the vector stream (paper Eq. 5).

    Computes an independent residual update Δv_ffn for the vector stream:

        ṽ_i     = v_i W_v                          linear projection  [B, N, d_v, 3]
        n_i     = || ṽ_i ||_2                      shape [B, N, d_v]  (rotation-invariant)
        γ_i     = σ( W_g n_i + b_g )               shape [B, N, d_v]  gate
        Δv_ffn  = ṽ_i ⊙ γ_i                        shape [B, N, d_v, 3]
        v_i'    = v_i + Δv_ffn                      residual connection

    Equivariance: γ depends only on norms (scalars), W_v acts on the channel
    dimension (not on spatial dim 3), so the output transforms as v under SO(3). ✓
    """

    def __init__(self, d_v: int, hidden_multiplier: int = 2):
        super().__init__()
        # W_v: linear projection on channel dimension (equivariant)
        self.W_v = nn.Linear(d_v, d_v, bias=False)
        # Gate network: norm → scalar gate
        hidden = d_v * hidden_multiplier
        self.gate_net = nn.Sequential(
            nn.Linear(d_v, hidden),       # W_g
            nn.SiLU(),
            nn.Linear(hidden, d_v),       # → gate logits
            nn.Sigmoid(),                 # σ → gate in (0,1)
        )
        # initialise close to identity (small initial update)
        nn.init.xavier_uniform_(self.W_v.weight)
        nn.init.zeros_(self.gate_net[-2].bias)
        nn.init.zeros_(self.gate_net[-2].weight)

    def delta(
        self,
        v: torch.Tensor,    # [B, N, d_v, 3]  current vector stream (already pre-normed if used as such)
    ) -> torch.Tensor:
        """
        Compute the equivariant FFN update Δv_ffn (no residual).

        Separated from forward() so that the encoder layer can route a
        pre-normalised v through the FFN while keeping the residual on the
        un-normalised stream:

            v = v + eq_ffn.delta( pre_norm(v) )
        """
        # Linear projection on channel dim: v @ W_v  (equivariant)
        v_proj = self.W_v(v.permute(0, 1, 3, 2)).permute(0, 1, 3, 2)  # [B, N, d_v, 3]

        # Norm per channel (rotation-invariant) — compute in float32 for fp16 safety
        # Use safe norm: (sum(x^2) + eps).sqrt() to avoid NaN gradient when v=0 (2D-only mode)
        n = (v_proj.float().pow(2).sum(dim=-1) + 1e-8).sqrt().to(v.dtype)  # [B, N, d_v]

        # Gate
        gamma = self.gate_net(n)              # [B, N, d_v]

        # Gated equivariant update
        delta_v_ffn = gamma.unsqueeze(-1) * v_proj  # [B, N, d_v, 3]
        return delta_v_ffn

    def forward(
        self,
        v: torch.Tensor,    # [B, N, d_v, 3]  current vector stream
    ) -> torch.Tensor:
        """Return updated v of shape [B, N, d_v, 3] (legacy path: v + Δv_ffn)."""
        return v + self.delta(v)


# ---------------------------------------------------------------------------
# 3.  EquivariantReadout
# ---------------------------------------------------------------------------

class EquivariantReadout(nn.Module):
    """
    Bridge vector stream information into the scalar stream for prediction.

    After the encoder finishes, the scalar stream h [B, N, d_s] and vector
    stream v [B, N, d_v, 3] carry complementary information.  Prediction
    heads (QM9 regression, etc.) operate on scalars only.  This module
    injects vector information into the scalar representation via
    rotation-invariant vector norms:

        n_i   = || v_i ||_2                     [B, N, d_v]   (invariant)
        h_aug = concat(h_i, n_i)                [B, N, d_s + d_v]
        h_out = Linear(d_s + d_v, d_s)(h_aug)   [B, N, d_s]

    Invariance: norms are SO(3)-invariant, so h_out is also invariant. ✓
    """

    def __init__(self, d_s: int, d_v: int):
        super().__init__()
        self.proj = nn.Linear(d_s + d_v, d_s)

    def forward(
        self,
        h: torch.Tensor,   # [B, N, d_s]
        v: torch.Tensor,   # [B, N, d_v, 3]
    ) -> torch.Tensor:
        """Return augmented scalar features [B, N, d_s]."""
        # Safe norm to avoid NaN gradient when v=0 (2D-only mode)
        v_norm = (v.float().pow(2).sum(dim=-1) + 1e-8).sqrt().to(v.dtype)  # [B, N, d_v]
        h_aug = torch.cat([h, v_norm], dim=-1)           # [B, N, d_s + d_v]
        return self.proj(h_aug)                          # [B, N, d_s]


# ---------------------------------------------------------------------------
# 4.  MaskPredHead  (pre-training Task 1)
# ---------------------------------------------------------------------------

class MaskPredHead(nn.Module):
    """
    Atom-type classification head for 2-D mask-then-predict pre-training.

    Loss: cross-entropy over masked positions.
    """

    def __init__(self, embed_dim: int, num_atom_types: int):
        super().__init__()
        self.dense  = nn.Linear(embed_dim, embed_dim)
        self.act    = nn.GELU()
        self.norm   = nn.LayerNorm(embed_dim)
        self.proj   = nn.Linear(embed_dim, num_atom_types)

    def forward(
        self,
        h_masked: torch.Tensor,    # [num_masked, embed_dim]
        labels:   torch.Tensor,    # [num_masked]  integer atom-type labels
    ) -> torch.Tensor:
        """Return scalar cross-entropy loss."""
        x = self.act(self.dense(h_masked))
        x = self.norm(x)
        logits = self.proj(x)                      # [num_masked, num_atom_types]
        loss = F.cross_entropy(logits, labels)
        return loss

    def predict(self, h_masked: torch.Tensor) -> torch.Tensor:
        """Return logits (for evaluation)."""
        x = self.act(self.dense(h_masked))
        x = self.norm(x)
        return self.proj(x)


# ---------------------------------------------------------------------------
# 5.  CoordDenoiseHead  (pre-training Task 2)
# ---------------------------------------------------------------------------

class CoordDenoiseHead(nn.Module):
    """
    Coordinate denoising head for 3-D pre-training.

    Predicts the displacement from the noisy coordinate to the true coordinate
    by combining scalar (MLP) weights with the learned vector-stream channels:

        Δr̂_i = Σ_d  w_i^d  * (v_i^d / ||v_i^d||)
        r̂_i  = r̃_i + Δr̂_i

    Loss: MSE(r̂, r_target)

    Equivariance: the unit vectors v_i^d / ||v_i^d|| are equivariant, and the
    weights w_i^d are invariant (from h_i), so Δr̂ is equivariant. ✓
    """

    def __init__(self, embed_dim: int, d_v: int):
        super().__init__()
        self.weight_net = nn.Sequential(
            nn.Linear(embed_dim, d_v),
            nn.SiLU(),
            nn.Linear(d_v, d_v),
        )

    def forward(
        self,
        h:          torch.Tensor,   # [B, N, embed_dim]  scalar stream
        v:          torch.Tensor,   # [B, N, d_v, 3]     vector stream
        pos_noisy:  torch.Tensor,   # [B, N, 3]  noisy coordinates (model input)
        pos_target: torch.Tensor,   # [B, N, 3]  clean coordinates (target)
        padding_mask: torch.Tensor, # [B, N]  True where padding
    ) -> torch.Tensor:
        """Return scalar MSE loss over non-padding atoms."""
        # Channel weights (invariant scalars)
        w = self.weight_net(h)                      # [B, N, d_v]

        # Unit vectors per channel (equivariant)
        v_norm = v.float().norm(dim=-1, keepdim=True).to(v.dtype) + 1e-6  # [B, N, d_v, 1]
        v_unit = v / v_norm                            # [B, N, d_v, 3]

        # Predicted displacement: sum over channels
        # w[B,N,d_v] * v_unit[B,N,d_v,3] → [B,N,d_v,3] → sum_d → [B,N,3]
        delta_r = (w.unsqueeze(-1) * v_unit).sum(dim=2)   # [B, N, 3]

        pos_pred = pos_noisy + delta_r                     # [B, N, 3]

        # MSE loss over non-padding atoms
        atom_mask = (~padding_mask).to(pos_noisy.dtype).unsqueeze(-1)  # [B, N, 1]
        sq_err = ((pos_pred - pos_target) ** 2 * atom_mask).sum()
        n_atoms = atom_mask.sum().clamp(min=1)
        loss = sq_err / n_atoms
        return loss


# ---------------------------------------------------------------------------
# 6.  CrossViewContrastiveHead  (pre-training Task 3)
# ---------------------------------------------------------------------------

class CrossViewContrastiveHead(nn.Module):
    """
    Chemical-Geometric cross-view contrastive head.

    Given graph-level representations z^chem and z^geo (both [B, d_s]),
    projects them into a shared contrastive space and computes InfoNCE loss.

    L_con = -1/B Σ_i  log[  exp(sim(q_i^chem, q_i^geo)/τ)
                           / Σ_j exp(sim(q_i^chem, q_j^geo)/τ)  ]
    """

    def __init__(self, embed_dim: int, proj_dim: int = 256, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature
        self.proj_chem = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, proj_dim),
        )
        self.proj_geo = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, proj_dim),
        )

    @staticmethod
    def _mean_pool(
        h: torch.Tensor,          # [T+1, B, d]  (T=N, first token is CLS)
        padding_mask: torch.Tensor # [B, T+1]
    ) -> torch.Tensor:
        """Mean-pool atom tokens (skip CLS at index 0)."""
        # h: [T+1, B, d] → [B, T+1, d]
        h = h.transpose(0, 1)                         # [B, T+1, d]
        atom_h = h[:, 1:, :]                          # [B, T, d]
        atom_mask = (~padding_mask[:, 1:]).float()    # [B, T]
        pooled = (atom_h * atom_mask.unsqueeze(-1)).sum(1)
        pooled = pooled / atom_mask.sum(1, keepdim=True).clamp(min=1)
        return pooled                                  # [B, d]

    def forward(
        self,
        z_chem: torch.Tensor,  # [B, embed_dim]  graph repr from chemical view
        z_geo:  torch.Tensor,  # [B, embed_dim]  graph repr from geometric view
    ) -> torch.Tensor:
        """Return scalar InfoNCE loss."""
        q_chem = F.normalize(self.proj_chem(z_chem), dim=-1)  # [B, proj_dim]
        q_geo  = F.normalize(self.proj_geo(z_geo),  dim=-1)   # [B, proj_dim]

        # Similarity matrix [B, B]
        sim = torch.matmul(q_chem, q_geo.T) / self.temperature  # [B, B]

        # InfoNCE: diagonal is positive pair
        labels = torch.arange(sim.size(0), device=sim.device)
        loss = F.cross_entropy(sim, labels)
        return loss
