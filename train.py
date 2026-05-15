#!/usr/bin/env python3 -u
# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""
Legacy entry point. Use fairseq_cli/train.py or fairseq-train instead.
"""

import sys

# PyTorch 2.x torch.distributed.launch passes --local-rank (hyphen) but
# Fairseq's argparse expects --local_rank (underscore). Normalise here.
sys.argv = [
    arg.replace("--local-rank=", "--local_rank=")
    if arg.startswith("--local-rank=") else arg
    for arg in sys.argv
]

from fairseq_cli.train import cli_main


if __name__ == "__main__":
    cli_main()
