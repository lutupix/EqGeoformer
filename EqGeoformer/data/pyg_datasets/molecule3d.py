# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Molecule3D benchmark (Wang et al., KDD 2021).

Source: https://github.com/divelab/MoleculeX

Expected raw layout under ``root/raw/``::

    combined_mols_0_to_1000000.sdf
    combined_mols_1000000_to_2000000.sdf
    combined_mols_2000000_to_3000000.sdf
    combined_mols_3000000_to_3899647.sdf
    properties.csv                     # cid, scf energy, homo, lumo, gap
    random_split/{train,valid,test}.csv
    scaffold_split/{train,valid,test}.csv

Each split csv is a single-column file of integer indices into the SDF stream
(matching the order returned by ``Chem.SDMolSupplier``).

Targets (in eV)::

    0  homo
    1  lumo
    2  gap          (= lumo - homo)
    3  scf_energy   (eV, raw scf energy from PubChemQC)
"""

import csv
import os
import os.path as osp

import numpy as np
import torch
from torch_geometric.data import Data, InMemoryDataset
from tqdm import tqdm

try:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
except ImportError:  # pragma: no cover
    Chem = None

from ogb.utils.features import atom_to_feature_vector, bond_to_feature_vector


HAR2EV = 27.2113825435  # SCF energy is reported in Hartree


SDF_FILES = [
    "combined_mols_0_to_1000000.sdf",
    "combined_mols_1000000_to_2000000.sdf",
    "combined_mols_2000000_to_3000000.sdf",
    "combined_mols_3000000_to_3899647.sdf",
]

PROPERTY_FILE = "properties.csv"
SPLIT_DIRS = {
    "random": "random_split",
    "scaffold": "scaffold_split",
}


class Molecule3D(InMemoryDataset):
    """PyG ``InMemoryDataset`` wrapper around Molecule3D.

    Args:
        root: dataset root, e.g. ``./datasets/molecule3d``.
        split_type: ``"random"`` or ``"scaffold"`` — controls which official
            split index files are returned via :py:meth:`get_idx_split`.
        transform / pre_transform / pre_filter: standard PyG hooks.
    """

    def __init__(
        self,
        root,
        split_type="random",
        transform=None,
        pre_transform=None,
        pre_filter=None,
    ):
        assert split_type in SPLIT_DIRS, (
            f"split_type must be one of {list(SPLIT_DIRS)}, got {split_type!r}"
        )
        self.split_type = split_type
        super().__init__(root, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(self.processed_paths[0])
        self.train_mean = 0.0
        self.train_std = 0.0

    # -- file lists ------------------------------------------------------
    @property
    def raw_file_names(self):
        return SDF_FILES + [PROPERTY_FILE]

    @property
    def processed_file_names(self):
        return "data_v1.pt"

    # Molecule3D raw files are large (>10GB) and not directly downloadable
    # via HTTP; users place them manually. We surface a clear error rather
    # than silently failing.
    def download(self):
        missing = [f for f in self.raw_file_names if not osp.exists(osp.join(self.raw_dir, f))]
        raise RuntimeError(
            "Molecule3D raw files not found in {0}.\n"
            "Missing: {1}\n"
            "Download from https://github.com/divelab/MoleculeX (Molecule3D "
            "benchmark) and extract them, plus split csvs under "
            "{0}/random_split/ and {0}/scaffold_split/.".format(self.raw_dir, missing)
        )

    # -- statistics utilities (mirror QM9 wrapper) -----------------------
    def mean(self, target, idxs):
        y = torch.cat([self.get(int(i)).y for i in idxs], dim=0)
        return y[:, target].mean().item()

    def std(self, target, idxs):
        y = torch.cat([self.get(int(i)).y for i in idxs], dim=0)
        return y[:, target].std().item()

    def atomref(self, target):  # pragma: no cover - not provided by Molecule3D
        return None

    # -- official splits -------------------------------------------------
    def get_idx_split(self):
        split_dir = osp.join(self.raw_dir, SPLIT_DIRS[self.split_type])
        out = {}
        for split in ("train", "valid", "test"):
            path = osp.join(split_dir, f"{split}.csv")
            if not osp.exists(path):
                raise RuntimeError(
                    f"Missing split file {path} for split_type={self.split_type!r}"
                )
            out[split] = torch.from_numpy(np.loadtxt(path, dtype=np.int64).reshape(-1))
        return out

    # -- processing ------------------------------------------------------
    def process(self):
        if Chem is None:
            raise RuntimeError("rdkit is required to process Molecule3D")

        # 1. read properties.csv → tensor [N, 4]  (homo, lumo, gap, scf in eV)
        prop_path = osp.join(self.raw_dir, PROPERTY_FILE)
        targets = []
        with open(prop_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Headers in the published file: "cid","scf energy","homo","lumo","gap".
                # Be tolerant of leading/trailing whitespace.
                row = {k.strip().lower(): v for k, v in row.items()}
                homo = float(row["homo"])
                lumo = float(row["lumo"])
                gap = float(row.get("gap", lumo - homo))
                scf = float(row["scf energy"]) * HAR2EV  # Hartree → eV
                targets.append([homo, lumo, gap, scf])
        targets = torch.tensor(targets, dtype=torch.float32)

        # 2. iterate SDFs, build Data list
        data_list = []
        global_idx = 0
        for sdf_name in SDF_FILES:
            sdf_path = osp.join(self.raw_dir, sdf_name)
            suppl = Chem.SDMolSupplier(sdf_path, removeHs=True, sanitize=True)
            for mol in tqdm(suppl, desc=f"parse {sdf_name}"):
                idx = global_idx
                global_idx += 1
                if mol is None:
                    continue
                if idx >= targets.size(0):
                    break

                conf = mol.GetConformer()
                pos = torch.tensor(conf.GetPositions(), dtype=torch.float32)

                atom_feats = [atom_to_feature_vector(a) for a in mol.GetAtoms()]
                x = torch.tensor(np.array(atom_feats, dtype=np.int64), dtype=torch.long)

                if mol.GetNumBonds() > 0:
                    edges, eattrs = [], []
                    for bond in mol.GetBonds():
                        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                        feat = bond_to_feature_vector(bond)
                        edges.append((i, j)); eattrs.append(feat)
                        edges.append((j, i)); eattrs.append(feat)
                    edge_index = torch.tensor(np.array(edges, dtype=np.int64).T, dtype=torch.long)
                    edge_attr = torch.tensor(np.array(eattrs, dtype=np.int64), dtype=torch.long)
                else:
                    edge_index = torch.zeros((2, 0), dtype=torch.long)
                    edge_attr = torch.zeros((0, 3), dtype=torch.long)

                data = Data()
                data.__num_nodes__ = int(x.size(0))
                data.x = x
                data.edge_index = edge_index
                data.edge_attr = edge_attr
                data.pos = pos
                data.y = targets[idx].unsqueeze(0)
                data.idx = idx

                if self.pre_filter is not None and not self.pre_filter(data):
                    continue
                if self.pre_transform is not None:
                    data = self.pre_transform(data)
                data_list.append(data)

        if global_idx != targets.size(0):
            print(
                f"[Molecule3D] WARNING: parsed {global_idx} mols but properties.csv "
                f"has {targets.size(0)} rows."
            )

        torch.save(self.collate(data_list), self.processed_paths[0])


# Map from human-readable target name to column index in Data.y
TARGET_NAME_TO_IDX = {
    "homo": 0,
    "lumo": 1,
    "gap": 2,
    "scf": 3,
}
