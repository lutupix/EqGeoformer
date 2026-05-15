"""
Composite self-supervised pre-training criterion for EqGeoformer.

Supports up to three losses summed with configurable weights:

  L = λ_reg * L_regression  +  λ_denoise * L_denoise
      [ + λ_mask * L_mask  +  λ_contrast * L_contrast ]

  L_regression : L1 loss on graph-level property (e.g. HOMO-LUMO gap)
  L_denoise    : MSE between predicted and true coordinates
  L_mask       : cross-entropy over masked atom types  (optional)
  L_contrast   : symmetric InfoNCE between 2D/3D views (optional)
"""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from fairseq import metrics
from fairseq.criterions import FairseqCriterion, register_criterion
from fairseq.dataclass import FairseqDataclass


@dataclass
class EqGeoformerPretrainCriterionConfig(FairseqDataclass):
    lambda_reg: float = field(
        default=1.0,
        metadata={"help": "weight for graph-level regression loss (L1)"},
    )
    lambda_denoise: float = field(
        default=1.0,
        metadata={"help": "weight for coordinate denoising loss"},
    )
    lambda_mask: float = field(
        default=0.0,
        metadata={"help": "weight for masked atom prediction loss (0 = disable)"},
    )
    lambda_contrast: float = field(
        default=0.0,
        metadata={"help": "weight for cross-view contrastive loss (0 = disable)"},
    )
    # Required by some Fairseq internals; not used in pre-training.
    regression_target: bool = field(default=False)


@register_criterion("eqgeoformer_pretrain", dataclass=EqGeoformerPretrainCriterionConfig)
class EqGeoformerPretrainCriterion(FairseqCriterion):
    """
    Three-task composite loss for EqGeoformer pre-training.

    Expected batch keys (from collator_pretrain):
        pos           : [B, N, 3]   noisy positions (encoder input)
        pos_target    : [B, N, 3]   clean positions (denoising target)
        masked_labels : [B, N_max]  atom types at masked positions (-100 elsewhere)
        x             : [B, N, 9]   atom features
    """

    def __init__(self, cfg: EqGeoformerPretrainCriterionConfig, task):
        super().__init__(task)
        self.lambda_reg      = cfg.lambda_reg
        self.lambda_denoise  = cfg.lambda_denoise
        self.lambda_mask     = cfg.lambda_mask
        self.lambda_contrast = cfg.lambda_contrast
        self.noise_scale     = getattr(task.cfg, "noise_scale", 0.1)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, model, sample, reduce=True):
        sample_size  = sample["nsamples"]
        batched_data = sample["net_input"]["batched_data"]

        # Unwrap Fairseq model wrapper → EqGeoformerMain encoder
        enc = model.encoder if hasattr(model, "encoder") else model

        # ---- Primary forward pass (non-pretrain mode → includes readout + head)
        model_output = model(**sample["net_input"])
        logits = model_output[0]     # [B, T+1, 1] or [B, T+1, num_classes]
        v      = model_output[1]     # [B, N, d_v, 3]

        # ---- Loss 1: graph-level regression (L1) ----------------------
        logits_cls = logits[:, 0, :]                       # [B, num_classes]
        targets = model.get_targets(sample, [logits_cls]).squeeze(-1)  # [B]
        l_reg = torch.nn.functional.l1_loss(logits_cls.squeeze(-1), targets, reduction="sum")

        # ---- Prepare node-level features for auxiliary losses ----------
        # Get h_nodes from the last encoder layer (via inner_states in extra)
        extra = model_output[2] if len(model_output) > 2 else {}
        inner_states = extra.get("inner_states", None)
        if inner_states is not None:
            h_nodes = inner_states[-1][1:].permute(1, 0, 2)  # [B, N, d_s]
        else:
            h_nodes = None

        pad_mask = batched_data["x"][:, :, 0].eq(0)         # [B, N]  True=padding

        # ---- Loss 2: coordinate denoising -----------------------------
        pos_target = batched_data.get("pos_target", None)
        if (
            self.lambda_denoise > 0
            and h_nodes is not None
            and pos_target is not None
            and hasattr(enc, "coord_denoise_head")
        ):
            l_denoise = enc.coord_denoise_head(
                h_nodes, v,
                batched_data["pos"],            # noisy (encoder input)
                pos_target,                      # clean (target)
                pad_mask,
            )
        else:
            l_denoise = logits.new_zeros(1).squeeze()

        # ---- Loss 3: masked atom prediction (optional) ----------------
        masked_labels = batched_data.get("masked_labels", None)
        if (
            self.lambda_mask > 0
            and masked_labels is not None
            and h_nodes is not None
            and hasattr(enc, "mask_pred_head")
        ):
            valid = masked_labels != -100
            if valid.any():
                l_mask = enc.mask_pred_head(h_nodes[valid], masked_labels[valid])
            else:
                l_mask = logits.new_zeros(1).squeeze()
        else:
            l_mask = logits.new_zeros(1).squeeze()

        # ---- Loss 4: cross-view contrastive (optional) ----------------
        if (
            self.lambda_contrast > 0
            and hasattr(enc, "contrast_head")
        ):
            bd_2d = dict(batched_data)
            bd_2d["pos"] = torch.zeros_like(batched_data["pos"])
            inner_2d, _ = enc.molecule_encoder(bd_2d, last_state_only=True)
            cls_2d = inner_2d[-1][0]

            inner_3d, _ = enc.molecule_encoder(batched_data, last_state_only=True)
            cls_3d = inner_3d[-1][0]

            l_contrast = enc.contrast_head(cls_2d, cls_3d)
        else:
            l_contrast = logits.new_zeros(1).squeeze()

        # ---- Combine --------------------------------------------------
        loss = (
            self.lambda_reg      * l_reg
            + self.lambda_denoise  * l_denoise
            + self.lambda_mask     * l_mask
            + self.lambda_contrast * l_contrast
        )

        logging_out = {
            "loss":          loss.data,
            "loss_reg":      l_reg.data,
            "loss_denoise":  l_denoise.data,
            "loss_mask":     l_mask.data,
            "loss_contrast": l_contrast.data,
            "sample_size":   sample_size,
            "nsentences":    sample_size,
            "ntokens":       sample_size,
        }
        return loss, sample_size, logging_out

    # ------------------------------------------------------------------
    # Metrics aggregation
    # ------------------------------------------------------------------

    @staticmethod
    def reduce_metrics(logging_outputs) -> None:
        sample_size  = sum(x.get("sample_size",   1) for x in logging_outputs)
        loss_sum     = sum(x.get("loss",          0) for x in logging_outputs)
        reg_sum      = sum(x.get("loss_reg",      0) for x in logging_outputs)
        mask_sum     = sum(x.get("loss_mask",     0) for x in logging_outputs)
        denoise_sum  = sum(x.get("loss_denoise",  0) for x in logging_outputs)
        contrast_sum = sum(x.get("loss_contrast", 0) for x in logging_outputs)

        metrics.log_scalar("loss",          loss_sum     / sample_size, sample_size, round=4)
        metrics.log_scalar("loss_reg",      reg_sum      / sample_size, sample_size, round=4)
        metrics.log_scalar("loss_mask",     mask_sum     / sample_size, sample_size, round=4)
        metrics.log_scalar("loss_denoise",  denoise_sum  / sample_size, sample_size, round=4)
        metrics.log_scalar("loss_contrast", contrast_sum / sample_size, sample_size, round=4)

    @staticmethod
    def logging_outputs_can_be_summed() -> bool:
        return True
