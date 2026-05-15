# EqGeoformer: Equivariant Geometric Transformer Pre-training for Molecular Property Prediction

This repository contains a PyTorch implementation of the anonymous submission **EqGeoformer**, a Transformer-style molecular representation model with parallel invariant scalar and equivariant vector streams, pre-trained with a composite self-supervised objective (coordinate denoising + scalar-vector contrastive alignment).

![](./docs/figure/overview.png)

## Installation

- Clone the repository

```shell
git clone <anonymous-repository-url> EqGeoformer
cd ./EqGeoformer
```

- Install the dependencies

```shell
conda env create -f requirement.yaml
conda activate eqgeoformer
pip install torch==1.7.1+cu110 torchvision==0.8.2+cu110 torchaudio==0.7.2 -f https://download.pytorch.org/whl/torch_stable.html
pip install torch_geometric==1.6.3
pip install torch_scatter==2.0.7
pip install torch_sparse==0.6.9
pip install rdkit-pypi cython
python setup.py build_ext --inplace
python setup_cython.py build_ext --inplace
pip install -e .
pip install --upgrade protobuf==3.20.1
pip install --upgrade tensorboard==2.9.1
pip install --upgrade tensorboardX==2.5.1
```

## Training a new Model

```shell
export data_path='./datasets/pcq-pos'   # path to processed PCQM4Mv2 3D data
export save_path='./logs/pretrain'      # output root
bash shells/pretrain_eqgeoformer.sh
```


## Finetune on Downstream Task

The following is an example of fine-tuning on the QM9 HOMO target (`task_idx=2`).

```shell
export model_type=eqgeoformer
export data_path='./dataset'                              # path to QM9 data
export ckpt_path='./checkpoints/eqgeoformer_pretrain.pt'  # path to pre-trained checkpoint
export task_idx=2                                         # 0–11 for different QM9 targets
export save_path='./logs/qm9_finetune'
bash shells/finetune_qm9.sh
```

## Acknowledgements
We thank the [Fairseq](https://github.com/facebookresearch/fairseq) and [Transformer-M](https://github.com/lsj2408/Transformer-M) repositories on which this code builds.
