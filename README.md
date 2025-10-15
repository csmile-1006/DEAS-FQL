<div align="left">
  <h1> <a href=https://arxiv.org/abs/2510.07730>DEAS</a> + OGBench </h1>
  <p style="font-size: 1.2em;">
    <a href="https://changyeon.site/deas"><strong>Website</strong></a> | 
    <a href="https://arxiv.org/abs/2510.07730"><strong>Paper</strong></a>
  </p>

  <img src="assets/deas.png" width="80%">
  
  This repository provides the re-implementation of DEAS with FQL introduced in: <br/>
  <a href=https://arxiv.org/abs/2510.07730>DEAS: DEtached value learning with Action Sequence for Scalable Offline RL</a><br/>
  <a href=https://changyeon.site>Changyeon Kim</a>, Haeone Lee, <a href=https://younggyo.me>Younggyo Seo</a>, <a href=https://sites.google.com/view/kiminlee>Kimin Lee</a>, <a href=https://yukezhu.me>Yuke Zhu</a><br/>
</div>

## Overview

DEAS is an offline RL framework that trains action-sequence critic separately from the policy through detached value learning, which enables stable learning while avoiding value overestimation.
## Installation Guide

DEAS requires Python 3.9+ and is based on JAX. The main dependencies are
`jax >= 0.4.26`, `ogbench == 1.1.0`, and `gymnasium == 0.29.1`.
To install the full dependencies, simply run:
```bash
pip install -r requirements.txt
```

For reproducing experiments with 10M/100M dataset, please download 100M data from [OGBench](https://github.com/seohongpark/ogbench) and place it to `~/.ogbench/data/`:
- cube-triple-play-100m-v0: https://rail.eecs.berkeley.edu/datasets/ogbench/cube-triple-play-100m-v0
- cube-quadruple-play-100m-v0: https://rail.eecs.berkeley.edu/datasets/ogbench/cube-quadruple-play-100m-v0
- puzzle-4x4-play-100m-v0: https://rail.eecs.berkeley.edu/datasets/ogbench/puzzle-4x4-play-100m-v0

## Usage

The main implementation of DEAS is in [agents/deas.py](agents/deas.py),
and implementations of three baselines (FQL, N-FQL, QC-FQL) can also be found in the same directory.\
Here are some example commands (see [the section below](#reproducing-the-main-results) for the complete list):
```bash
# DEAS script for 1M experiments
bash ./scripts/small/deas.sh ${DEVICE_ID:-0} ${SEED:-0} ${ACTION_SEQUENCE=-4} ${TASK_NAME:-"cube-double"} ${TASK_ID:=2} ${ALPHA:=-300.0} ${DISCOUNT1:-0.9} ${DISCOUNT2:-0.99} ${SUPPORT_TYPE:-"data_centric"} ${NORMALIZE_Q:-"False"}
# DEAS on OGBench cube-double (offline RL)
bash ./scripts/small/deas.sh 0 0 4 cube-double 2 300.0 0.9 0.99 data_centric False

# DEAS script for 10M/100M experiments
bash ./scripts/large/deas.sh ${DEVICE_ID:-0} ${SEED:-0} ${ACTION_SEQUENCE=-4} ${TASK_NAME:-"cube-double"} ${TASK_ID:=2} ${ALPHA:=-300.0} ${DISCOUNT1:-0.9} ${DISCOUNT2:-0.99} ${SUPPORT_TYPE:-"data_centric"} ${NUM_DATASETS:-10}
# DEAS on OGBench cube-triple (offline RL)
bash ./scripts/large/deas.sh 0 0 4 cube-triple 2 1.0 0.9 0.99 data_centric 10
```

## Tips for hyperparameter tuning

Here are some general tips for FQL's hyperparameter tuning for new tasks:

* The most important hyperparameter is the BC coefficient (`--agent.alpha`).
  This needs to be individually tuned for each environment.
* Considering using BRONet value network would lead to better performance in some cases.
* Setting `--agent.normalize_q_loss=True` makes `alpha` invariant to the scale of the Q-values.
  **For new environments, we highly recommend turning on this flag** (`--agent.normalize_q_loss=True`)
  and tuning `alpha` starting from `[0.03, 0.1, 0.3, 1, 3, 10]`.

## Reproducing the main results

We provide the complete list of the **exact command-line flags**
used to produce the main results of FQL in the paper.

<details>
<summary><b>Click to expand the full list of commands</b></summary>

### Offline RL

#### DEAS on state-based OGBench (default tasks)

```bash
# DEAS on OGBench cube-double-play-singletask-v0 (=cube-double-play-singletask-task2-v0)
bash ./scripts/small/deas.sh 0 0 4 cube-double 2 300.0 0.9 0.99 data_centric False
# DEAS on OGBench scene-play-singletask-v0 (=scene-play-singletask-task2-v0)
bash ./scripts/small/deas.sh 0 0 8 scene 2 3.0 0.9 0.99 universal True
# DEAS on OGBench puzzle-3x3-play-singletask-v0 (=puzzle-3x3-play-singletask-task4-v0)
bash ./scripts/small/deas.sh 0 0 8 puzzle-3x3 4 3.0 0.9 0.99 universal True
# DEAS on OGBench cube-triple-play-singletask-v0 (=cube-triple-play-singletask-task2-v0)
bash ./scripts/large/deas.sh 0 0 4 cube-triple 2 1.0 0.9 0.999 data_centric 10
# DEAS on OGBench puzzle-4x4-play-singletask-v0 (=puzzle-4x4-play-singletask-task4-v0)
bash ./scripts/large/deas.sh 0 0 8 puzzle-4x4 2 3.0 0.9 0.999 universal 10
# DEAS on OGBench cube-quadruple-play-singletask-v0 (=cube-quadruple-play-singletask-task2-v0)
bash ./scripts/large/deas.sh 0 0 4 cube-quadruple 2 1.0 0.9 0.999 universal 100
```

#### FQL on state-based OGBench (all tasks)

```bash
# DEAS on OGBench cube-double-play-singletask-v0 (=cube-double-play-singletask-task2-v0)
bash ./scripts/small/deas.sh 0 0 4 cube-double 1 300.0 0.9 0.99 data_centric False
bash ./scripts/small/deas.sh 0 0 4 cube-double 2 300.0 0.9 0.99 data_centric False
bash ./scripts/small/deas.sh 0 0 4 cube-double 3 300.0 0.9 0.99 data_centric False
bash ./scripts/small/deas.sh 0 0 4 cube-double 4 300.0 0.9 0.99 data_centric False
bash ./scripts/small/deas.sh 0 0 4 cube-double 5 300.0 0.9 0.99 data_centric False
# DEAS on OGBench scene-play-singletask-v0 (=scene-play-singletask-task2-v0)
bash ./scripts/small/deas.sh 0 0 8 scene 1 3.0 0.9 0.99 universal True
bash ./scripts/small/deas.sh 0 0 8 scene 2 3.0 0.9 0.99 universal True
bash ./scripts/small/deas.sh 0 0 8 scene 3 3.0 0.9 0.99 universal True
bash ./scripts/small/deas.sh 0 0 8 scene 4 3.0 0.9 0.99 universal True
bash ./scripts/small/deas.sh 0 0 8 scene 5 3.0 0.9 0.99 universal True
# DEAS on OGBench puzzle-3x3-play-singletask-v0 (=puzzle-3x3-play-singletask-task4-v0)
bash ./scripts/small/deas.sh 0 0 8 puzzle-3x3 1 3.0 0.9 0.99 universal True
bash ./scripts/small/deas.sh 0 0 8 puzzle-3x3 2 3.0 0.9 0.99 universal True
bash ./scripts/small/deas.sh 0 0 8 puzzle-3x3 3 3.0 0.9 0.99 universal True
bash ./scripts/small/deas.sh 0 0 8 puzzle-3x3 4 3.0 0.9 0.99 universal True
bash ./scripts/small/deas.sh 0 0 8 puzzle-3x3 5 3.0 0.9 0.99 universal True
# DEAS on OGBench cube-triple-play-singletask-v0 (=cube-triple-play-singletask-task2-v0)
bash ./scripts/large/deas.sh 0 0 4 cube-triple 1 1.0 0.9 0.999 data_centric 10
bash ./scripts/large/deas.sh 0 0 4 cube-triple 2 1.0 0.9 0.999 data_centric 10
bash ./scripts/large/deas.sh 0 0 4 cube-triple 3 1.0 0.9 0.999 data_centric 10
bash ./scripts/large/deas.sh 0 0 4 cube-triple 4 1.0 0.9 0.999 data_centric 10
bash ./scripts/large/deas.sh 0 0 4 cube-triple 5 1.0 0.9 0.999 data_centric 10
# DEAS on OGBench puzzle-4x4-play-singletask-v0 (=puzzle-4x4-play-singletask-task4-v0)
bash ./scripts/large/deas.sh 0 0 8 puzzle-4x4 1 3.0 0.9 0.999 universal 10
bash ./scripts/large/deas.sh 0 0 8 puzzle-4x4 2 3.0 0.9 0.999 universal 10
bash ./scripts/large/deas.sh 0 0 8 puzzle-4x4 3 3.0 0.9 0.999 universal 10
bash ./scripts/large/deas.sh 0 0 8 puzzle-4x4 4 3.0 0.9 0.999 universal 10
bash ./scripts/large/deas.sh 0 0 8 puzzle-4x4 5 3.0 0.9 0.999 universal 10
# DEAS on OGBench cube-quadruple-play-singletask-v0 (=cube-quadruple-play-singletask-task2-v0)
bash ./scripts/large/deas.sh 0 0 4 cube-quadruple 1 1.0 0.9 0.999 universal 100
bash ./scripts/large/deas.sh 0 0 4 cube-quadruple 2 1.0 0.9 0.999 universal 100
bash ./scripts/large/deas.sh 0 0 4 cube-quadruple 3 1.0 0.9 0.999 universal 100
bash ./scripts/large/deas.sh 0 0 4 cube-quadruple 4 1.0 0.9 0.999 universal 100
bash ./scripts/large/deas.sh 0 0 4 cube-quadruple 5 1.0 0.9 0.999 universal 100
```

#### FQL, N-FQL, and QC-FQL (examples)

```bash
# FQL on OGBench cube-triple-play-singletask-v0
bash ./scripts/large/fql.sh 0 0 cube-triple 2 3.0 0.99 0.99 10
# N-FQL on OGBench cube-triple-play-singletask-v0
bash ./scripts/large/nfql.sh 0 0 cube-triple 2 3.0 0.99 0.99 10 4
# QC-FQL on OGBench cube-triple-play-singletask-v0
bash ./scripts/large/qcfql.sh 0 0 4 cube-triple 2 3.0 0.999 0.999 10
```
</details>

## Acknowledgments

This codebase is built on top of [OGBench](https://github.com/seohongpark/ogbench) and [FQL](https://github.com/seohongpark.fql).

## Citation
```bibtex
@article{kim2025deas,
    title={DEAS: DEtached value learning with Action Sequence for Scalable Offline RL},
    author={Changyeon Kim and Haewon Lee and Younggyo Seo and Kimin Lee and Yuke Zhu},
    journal={arXiv:2510.07730},
    year={2025},
}
```

