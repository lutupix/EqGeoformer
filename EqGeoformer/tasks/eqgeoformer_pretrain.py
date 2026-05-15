"""
Fairseq task: EqGeoformer composite self-supervised pre-training.

Three objectives trained jointly:
  1. Masked atom prediction        (cross-entropy)
  2. 3D coordinate denoising       (MSE)
  3. Chemical-geometric cross-view contrastive learning  (InfoNCE)

Usage (via --user-dir):
    fairseq-train ... --task eqgeoformer_pretrain --arch eqgeoformer_base ...
"""

import logging
import contextlib
import numpy as np

import torch
from dataclasses import dataclass, field
from omegaconf import II, OmegaConf, open_dict
from typing import Optional

from fairseq.tasks import FairseqDataclass, FairseqTask, register_task
from fairseq.data import NestedDictionaryDataset, NumSamplesDataset, data_utils

from ..data.dataset import (
    PCQPreprocessedData,
    BatchedDataDataset,
    EpochShuffleDataset,
    TargetDataset,
)

logger = logging.getLogger(__name__)


@dataclass
class EqGeoformerPretrainConfig(FairseqDataclass):
    data_path: str = field(
        default="",
        metadata={"help": "path to data directory"},
    )
    dataset_name: str = field(
        default="PCQM4M-LSC-V2-3D",
        metadata={"help": "name of the dataset"},
    )
    noise_scale: float = field(
        default=0.1,
        metadata={"help": "std of Gaussian noise added to coordinates for denoising task"},
    )
    mask_ratio: float = field(
        default=0.15,
        metadata={"help": "fraction of atoms to mask for masked atom prediction"},
    )
    sandwich_ln: bool = field(
        default=False,
        metadata={"help": "apply layernorm via sandwich form"},
    )
    num_classes: int = field(
        default=1,
        metadata={"help": "placeholder; not used in pre-training"},
    )
    max_positions: int = field(
        default=512,
        metadata={"help": "max tokens per example"},
    )
    num_atoms: int = field(
        default=512 * 9,
        metadata={"help": "number of atom types in the graph"},
    )
    num_edges: int = field(
        default=512 * 3,
        metadata={"help": "number of edge types in the graph"},
    )
    num_in_degree: int = field(
        default=512,
        metadata={"help": "number of in degree types in the graph"},
    )
    num_out_degree: int = field(
        default=512,
        metadata={"help": "number of out degree types in the graph"},
    )
    num_spatial: int = field(
        default=512,
        metadata={"help": "number of spatial types in the graph"},
    )
    num_edge_dis: int = field(
        default=128,
        metadata={"help": "number of edge dis types in the graph"},
    )
    multi_hop_max_dist: int = field(
        default=5,
        metadata={"help": "max distance of multi-hop edges"},
    )
    edge_type: str = field(
        default="multi_hop",
        metadata={"help": "edge type in the graph"},
    )
    holdout_ratio: float = field(
        default=0.0,
        metadata={"help": "fraction of training set to hold out as 3D validation "
                  "(0 = use official valid set; 1/11 ≈ 0.0909 recommended)"},
    )
    seed: int = II("common.seed")


@register_task("eqgeoformer_pretrain", dataclass=EqGeoformerPretrainConfig)
class EqGeoformerPretrainTask(FairseqTask):
    """
    Self-supervised pre-training task for EqGeoformer.

    The batch produced by the collator contains the usual 3D molecule fields
    plus:
        masked_labels : [B, N_max]  (-100 = not masked / padding)
        pos_noisy     : [B, N, 3]   noisy positions fed to encoder (stored as pos)
        pos_target    : [B, N, 3]   clean coordinates for denoising regression
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self.dm = PCQPreprocessedData(
            dataset_name=cfg.dataset_name,
            dataset_path=cfg.data_path,
        )

    @classmethod
    def setup_task(cls, cfg, **kwargs):
        return cls(cfg)

    def load_dataset(self, split, combine=False, **kwargs):
        assert split in ["train", "valid", "test"]

        if split == "train":
            batched_data = self.dm.dataset_train
        elif split == "valid":
            batched_data = self.dm.dataset_val
        else:
            batched_data = self.dm.dataset_test

        # Training: use pretrain collator (noise + masking).
        # Validation/test: use clean 3D collator (no noise, no masking)
        # so that valid loss reflects true regression quality.
        if split == "train":
            batched_data = BatchedDataDataset(
                batched_data,
                dataset_version="3D_pretrain",
                max_node=self.dm.max_node,
                multi_hop_max_dist=self.dm.multi_hop_max_dist,
                spatial_pos_max=self.dm.spatial_pos_max,
                mask_ratio=self.cfg.mask_ratio,
                noise_scale=self.cfg.noise_scale,
            )
        else:
            batched_data = BatchedDataDataset(
                batched_data,
                dataset_version="3D",
                max_node=self.dm.max_node,
                multi_hop_max_dist=self.dm.multi_hop_max_dist,
                spatial_pos_max=self.dm.spatial_pos_max,
            )

        target = TargetDataset(batched_data)

        dataset = NestedDictionaryDataset(
            {
                "nsamples": NumSamplesDataset(),
                "net_input": {"batched_data": batched_data},
                "target": target,
            },
            sizes=np.array([1] * len(batched_data)),
        )

        if split == "train":
            dataset = EpochShuffleDataset(
                dataset, size=len(batched_data), seed=self.cfg.seed
            )

        logger.info("Loaded %s with #samples: %d", split, len(dataset))
        self.datasets[split] = dataset
        return self.datasets[split]

    def build_model(self, cfg):
        from fairseq import models

        with open_dict(cfg) if OmegaConf.is_config(cfg) else contextlib.ExitStack():
            cfg.max_positions = self.cfg.max_positions

        return models.build_model(cfg, self)

    def max_positions(self):
        return self.cfg.max_positions

    @property
    def source_dictionary(self):
        return None

    @property
    def target_dictionary(self):
        return None
