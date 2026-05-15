"""
EqGeoformer model registration for Fairseq.

Registers:
  @register_model("EqGeoformer")        → EqGeoformerModel
  @register_model_architecture(...)   → eqgeoformer_base  (12-layer, d=768, H=32)
  @register_model_architecture(...)   → eqgeoformer_qm9   (fine-tuning variant)
"""

import logging

import torch
import torch.nn as nn
from fairseq import utils
from fairseq.models import (
    FairseqEncoder,
    FairseqEncoderModel,
    register_model,
    register_model_architecture,
)
from fairseq.modules import LayerNorm
from fairseq.utils import safe_hasattr

from ..modules import EqGeoformerEncoder
from ..modules.eqgeoformer_layers import (
    EquivariantReadout,
    MaskPredHead,
    CoordDenoiseHead,
    CrossViewContrastiveHead,
)
from ..models.transformer_m import ClassificationHead   # reuse existing head

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Fairseq model wrapper
# ---------------------------------------------------------------------------

@register_model("EqGeoformer")
class EqGeoformerModel(FairseqEncoderModel):
    """
    EqGeoformer: geometry-enhanced equivariant graph Transformer.

    Wraps EqGeoformerEncoder in a Fairseq model.  The encoder outputs:
        inner_states : list of [T+1, B, d_s]
        v_final      : [B, N, d_v, 3]

    The model head reads from inner_states[-1] (CLS token) for graph-level
    property prediction, exactly as in Transformer-M.
    """

    def __init__(self, args, encoder):
        super().__init__(encoder)
        self.args = args
        self.encoder_embed_dim = args.encoder_embed_dim

    @staticmethod
    def add_args(parser):
        """Add model-specific arguments."""
        # Inherit all Transformer-M args
        parser.add_argument("--remove-head", action="store_true",
                            help="remove prediction head (for fine-tuning)")
        parser.add_argument("--load-qm9", type=bool, default=False,
                            help="use QM9 fine-tuning variant")
        parser.add_argument("--mode-prob", type=str, default="0.2,0.2,0.6",
                            help="2D+3D / 2D / 3D mode sampling probabilities")
        parser.add_argument("--add-3d", action="store_true",
                            help="add 3D Gaussian distance bias")
        parser.add_argument("--no-2d", action="store_true",
                            help="disable 2D topology encodings")
        parser.add_argument("--num-3d-bias-kernel", type=int, default=128,
                            help="number of Gaussian kernels for 3D bias")
        parser.add_argument("--droppath-prob", type=float, default=0.0,
                            help="stochastic depth probability")
        parser.add_argument("--dropout", type=float, metavar="D",
                            help="dropout probability")
        parser.add_argument("--attention-dropout", type=float, metavar="D",
                            help="dropout for attention weights")
        parser.add_argument("--act-dropout", type=float, metavar="D",
                            help="dropout after FFN activation")
        parser.add_argument("--encoder-ffn-embed-dim", type=int, metavar="N")
        parser.add_argument("--encoder-layers", type=int, metavar="N")
        parser.add_argument("--encoder-attention-heads", type=int, metavar="N")
        parser.add_argument("--encoder-embed-dim", type=int, metavar="N")
        parser.add_argument("--encoder-learned-pos", action="store_true")
        parser.add_argument("--no-token-positional-embeddings", action="store_true")
        parser.add_argument("--num-segment", type=int, metavar="N")
        parser.add_argument("--max-positions", type=int)
        parser.add_argument("--sentence-class-num", type=int, metavar="N")
        parser.add_argument("--sent-loss", action="store_true")
        parser.add_argument("--apply-init", action="store_true")
        parser.add_argument("--activation-fn",
                            choices=utils.get_available_activation_fns())
        parser.add_argument("--pooler-activation-fn",
                            choices=utils.get_available_activation_fns())
        parser.add_argument("--encoder-normalize-before", action="store_true")
        # EqGeoformer-specific
        parser.add_argument("--vec-dim", type=int, default=0,
                            help="vector stream channels (0 → default 256)")
        parser.add_argument("--num-rbf", type=int, default=64,
                            help="Gaussian RBF basis functions for vector init")
        parser.add_argument("--r-max", type=float, default=10.0,
                            help="maximum distance for RBF (Å)")
        # Pre-training
        parser.add_argument("--pretrain", action="store_true",
                            help="attach pre-training heads (mask/denoise/contrast)")
        parser.add_argument("--num-atoms-vocab", type=int, default=512,
                            help="vocabulary size for masked atom prediction head")
        parser.add_argument("--contrast-proj-dim", type=int, default=256,
                            help="projection dimension for cross-view contrastive head")
        parser.add_argument("--contrastive-temperature", type=float, default=0.1,
                            help="InfoNCE softmax temperature")

    @classmethod
    def build_model(cls, args, task):
        eqgeoformer_base_architecture(args)

        if not safe_hasattr(args, "max_positions"):
            try:
                args.max_positions = args.tokens_per_sample
            except Exception:
                args.max_positions = args.max_nodes

        logger.info(args)

        if getattr(args, "load_qm9", False):
            encoder = EqGeoformerQM9(args)
        else:
            encoder = EqGeoformerMain(args)

        return cls(args, encoder)

    def forward(self, batched_data, **kwargs):
        return self.encoder(batched_data, **kwargs)

    def max_positions(self):
        return self.encoder.max_positions


# ---------------------------------------------------------------------------
# Encoder wrappers (analogue of TransformerM / TransformerMQM9)
# ---------------------------------------------------------------------------

class EqGeoformerMain(FairseqEncoder):
    """Pre-training / PCQM4Mv2 encoder."""

    def __init__(self, args):
        super().__init__(dictionary=None)
        self.max_positions = args.max_positions

        self.molecule_encoder = EqGeoformerEncoder(
            num_atoms=args.num_atoms,
            num_in_degree=args.num_in_degree,
            num_out_degree=args.num_out_degree,
            num_edges=args.num_edges,
            num_spatial=args.num_spatial,
            num_edge_dis=args.num_edge_dis,
            edge_type=args.edge_type,
            multi_hop_max_dist=args.multi_hop_max_dist,
            num_encoder_layers=args.encoder_layers,
            embedding_dim=args.encoder_embed_dim,
            ffn_embedding_dim=args.encoder_ffn_embed_dim,
            num_attention_heads=args.encoder_attention_heads,
            dropout=args.dropout,
            attention_dropout=args.attention_dropout,
            activation_dropout=args.act_dropout,
            encoder_normalize_before=args.encoder_normalize_before,
            apply_init=args.apply_init,
            activation_fn=args.activation_fn,
            sandwich_ln=args.sandwich_ln,
            droppath_prob=args.droppath_prob,
            add_3d=args.add_3d,
            num_3d_bias_kernel=args.num_3d_bias_kernel,
            no_2d=args.no_2d,
            mode_prob=args.mode_prob,
            vec_dim=getattr(args, "vec_dim", 0),
            num_rbf=getattr(args, "num_rbf", 64),
            r_max=getattr(args, "r_max", 10.0),
        )

        self.load_softmax = not getattr(args, "remove_head", False)

        d_s = args.encoder_embed_dim
        d_v = self.molecule_encoder.vec_dim

        # Equivariant readout: inject vector norms into scalar stream
        self.readout = EquivariantReadout(d_s, d_v)

        self.lm_head_transform_weight = nn.Linear(d_s, d_s)
        self.activation_fn = utils.get_activation_fn(args.activation_fn)
        self.layer_norm = LayerNorm(d_s)

        if self.load_softmax:
            self.lm_output_learned_bias = nn.Parameter(torch.zeros(1))
            self.embed_out = nn.Linear(d_s, 1, bias=False)
            self.proj_out = None
        else:
            self.embed_out = None
            self.proj_out = ClassificationHead(
                d_s,
                d_s,
                args.num_classes,
                args.activation_fn,
            )

        # Pre-training heads (attached when --pretrain flag is set)
        if getattr(args, "pretrain", False):
            # num_atoms in the task config is num_atoms * 9 (multi-feature embed),
            # but the atom-type vocabulary for mask prediction is just num_atoms.
            num_atom_types = getattr(args, "num_atoms_vocab", 512)
            self.mask_pred_head    = MaskPredHead(d_s, num_atom_types)
            self.coord_denoise_head = CoordDenoiseHead(d_s, d_v)
            self.contrast_head     = CrossViewContrastiveHead(
                d_s,
                proj_dim=getattr(args, "contrast_proj_dim", 256),
                temperature=getattr(args, "contrastive_temperature", 0.1),
            )

    def forward(
        self,
        batched_data,
        perturb=None,
        segment_labels=None,
        masked_tokens=None,
        pretrain_mode: bool = False,
        **unused,
    ):
        inner_states, v = self.molecule_encoder(
            batched_data, perturb=perturb, last_state_only=False
        )

        if pretrain_mode:
            # Return raw encoder outputs for pre-training losses.
            # inner_states[-1] : [T+1, B, d_s]
            # v                : [B, N, d_v, 3]
            return inner_states, v

        # ---- Equivariant readout: inject vector norms into scalar stream --
        # inner_states[-1]: [T+1, B, d_s]  →  [B, T+1, d_s]
        x = inner_states[-1].transpose(0, 1)            # [B, T+1, d_s]
        # Readout operates on atom tokens (skip CLS at index 0)
        h_atoms = x[:, 1:, :]                           # [B, N, d_s]
        h_atoms = self.readout(h_atoms, v)               # [B, N, d_s]
        x = torch.cat([x[:, :1, :], h_atoms], dim=1)    # [B, T+1, d_s]

        # ---- Prediction head ---
        if self.load_softmax:
            x = self.layer_norm(
                self.activation_fn(self.lm_head_transform_weight(x))
            )
            x = self.embed_out(x)
            x = x + self.lm_output_learned_bias
        else:
            x = self.proj_out(x)

        return x, v, {"inner_states": inner_states}

    def max_positions(self):
        return self.max_positions

    def upgrade_state_dict_named(self, state_dict, name):
        """Allow loading pretrained checkpoints for fine-tuning.

        处理三类不兼容：
        1. 删除 Transformer-M 特有而 EqGeoformer 没有的键（embed_out, atom_proc 等）
        2. 删除 EqGeoformer 预训练专用头（mask_pred_head, coord_denoise_head, contrast_head）
        3. 用当前模型的随机初始化参数填充微调新增键（proj_out 等）
        """
        if not self.load_softmax:
            # --- 1. 删除 checkpoint 中多余的键 ---
            for k in list(state_dict.keys()):
                if any(
                    s in k
                    for s in [
                        "embed_out.weight",
                        "sentence_projection_layer.weight",
                        "lm_output_learned_bias",
                        "node_proc",
                        "proj_out.ln",
                        "atom_proc",           # Transformer-M 坐标去噪头
                        "mask_pred_head",       # EqGeoformer 预训练头
                        "coord_denoise_head",   # EqGeoformer 预训练头
                        "contrast_head",        # EqGeoformer 预训练头
                    ]
                ):
                    del state_dict[k]

            # --- 2. 用当前模型参数填充 checkpoint 中缺失的键 ---
            # 使用 state_dict() 而非 named_parameters()，以包含 register_buffer 的张量
            # （如 RBFLayer 中的 centers/width）
            current_sd = {
                "encoder." + k: v for k, v in self.state_dict().items()
            }
            for k, v in current_sd.items():
                if k not in state_dict:
                    state_dict[k] = v
        return state_dict


class EqGeoformerQM9(EqGeoformerMain):
    """
    QM9 fine-tuning variant.

    Inherits EqGeoformerMain but disables mode sampling (always uses 2D+3D)
    and targets a single scalar output.
    """

    def __init__(self, args):
        # Force mode_prob to "0,0,1" (always 3D) during fine-tuning
        original_mode_prob = args.mode_prob
        args.mode_prob = "0.0,0.0,1.0"
        super().__init__(args)
        args.mode_prob = original_mode_prob


# ---------------------------------------------------------------------------
# Architecture defaults
# ---------------------------------------------------------------------------

@register_model_architecture("EqGeoformer", "eqgeoformer_base")
def eqgeoformer_base_architecture(args):
    args.dropout                      = getattr(args, "dropout",                      0.1)
    args.attention_dropout            = getattr(args, "attention_dropout",            0.1)
    args.act_dropout                  = getattr(args, "act_dropout",                  0.0)
    args.encoder_ffn_embed_dim        = getattr(args, "encoder_ffn_embed_dim",        768)
    args.encoder_layers               = getattr(args, "encoder_layers",               12)
    args.encoder_attention_heads      = getattr(args, "encoder_attention_heads",      32)
    args.encoder_embed_dim            = getattr(args, "encoder_embed_dim",            768)
    args.encoder_learned_pos          = getattr(args, "encoder_learned_pos",          True)
    args.no_token_positional_embeddings = getattr(args, "no_token_positional_embeddings", False)
    args.num_segment                  = getattr(args, "num_segment",                  2)
    args.sentence_class_num           = getattr(args, "sentence_class_num",           2)
    args.sent_loss                    = getattr(args, "sent_loss",                    False)
    args.apply_init                   = getattr(args, "apply_init",                   True)
    args.activation_fn                = getattr(args, "activation_fn",                "gelu")
    args.pooler_activation_fn         = getattr(args, "pooler_activation_fn",         "tanh")
    args.encoder_normalize_before     = getattr(args, "encoder_normalize_before",     True)
    args.sandwich_ln                  = getattr(args, "sandwich_ln",                  False)
    args.droppath_prob                = getattr(args, "droppath_prob",                0.0)
    args.add_3d                       = getattr(args, "add_3d",                       True)
    args.num_3d_bias_kernel           = getattr(args, "num_3d_bias_kernel",           128)
    args.no_2d                        = getattr(args, "no_2d",                        False)
    args.mode_prob                    = getattr(args, "mode_prob",                    "0.2,0.2,0.6")
    # EqGeoformer-specific defaults
    args.vec_dim                      = getattr(args, "vec_dim",                      0)   # 0 → 256
    args.num_rbf                      = getattr(args, "num_rbf",                      64)
    args.r_max                        = getattr(args, "r_max",                        10.0)
    # Pre-training
    args.pretrain                     = getattr(args, "pretrain",                     False)
    args.num_atoms_vocab              = getattr(args, "num_atoms_vocab",              512)
    args.contrast_proj_dim            = getattr(args, "contrast_proj_dim",            256)
    args.contrastive_temperature      = getattr(args, "contrastive_temperature",      0.1)


@register_model_architecture("EqGeoformer", "eqgeoformer_pretrain")
def eqgeoformer_pretrain_architecture(args):
    eqgeoformer_base_architecture(args)
    args.pretrain                     = getattr(args, "pretrain",                     True)
    args.add_3d                       = getattr(args, "add_3d",                       True)
    args.mode_prob                    = getattr(args, "mode_prob",                    "0.2,0.2,0.6")


@register_model_architecture("EqGeoformer", "eqgeoformer_qm9")
def eqgeoformer_qm9_architecture(args):
    eqgeoformer_base_architecture(args)
    args.load_qm9    = getattr(args, "load_qm9",    True)
    args.mode_prob   = getattr(args, "mode_prob",   "0.0,0.0,1.0")
    args.add_3d      = getattr(args, "add_3d",      True)
