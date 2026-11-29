# NeuroRoute

### MLP-Based Intelligent Routing & Multi-Optimizer Performance Analysis

**Learn routing decisions. Build valid tours. Explain optimizer behaviour with reproducible evidence.**

NeuroRoute is an intelligent routing system for the Travelling Salesperson Problem (TSP). A Multilayer Perceptron (MLP), written from scratch in NumPy, learns to choose the next city of a tour. Five optimizers, also written from scratch (**SGD, SGD with Momentum, AdaGrad, RMSprop and Adam**), are compared under controlled training conditions. The project links classification performance with route quality, convergence, execution time and algorithmic complexity.

> **Current status:** Member 1 (data pipeline), Member 2 (MLP model, route decoder, gradient tests) and Member 3 (five optimizers, controlled trainer, baseline and equal-budget tuned benchmarks over seeds 42/43/44, route evaluation, exact Held-Karp optimality check, charts and tables) are implemented and complete; **37/37 unit tests pass**, and the whole project was reproduced from a clean environment with the pinned dependencies. Only Member 4's written report and the submission tasks remain. Items marked *awaiting teammate review* still need a second reviewer. Every decoded tour is valid, but the learned tours are **longer than Nearest Neighbour tours**. See [Key findings](#7-key-findings).

| Project detail | Value |
| --- | --- |
| GitHub repository | [srimonishan/neuroroute-mlp](https://github.com/srimonishan/neuroroute-mlp) |
| Module | PUSL2099 - Algorithms for Machine Learning |
| Assessment | C1 group coursework; 50% of the module mark |
| Team | Bhagya, Zaid, Monishan, Sathish |
| Coursework marking | Implementation 50%; analysis and report quality 50% |
| Submission | DLE; deadline TBD in the supplied provisional guidelines |
| Stack | Python 3.14, NumPy (all core maths), pandas (tables), Matplotlib (charts), unittest; no deep-learning frameworks |

**GitHub description:**

> MLP-based intelligent routing for the Travelling Salesperson Problem, benchmarking SGD, Momentum, Adam, RMSprop, and AdaGrad through reproducible experiments, route-quality evaluation, and complexity analysis.

## Contents

**Project report**

1. [Overview and problem](#1-overview-and-problem)
2. [Data pipeline](#2-data-pipeline)
3. [Model architecture and system pipeline](#3-model-architecture-and-system-pipeline)
4. [The five optimizers](#4-the-five-optimizers)
5. [Experiment methodology](#5-experiment-methodology)
6. [Results](#6-results)
7. [Key findings](#7-key-findings)
8. [Complexity](#8-complexity)
9. [Limitations](#9-limitations)
10. [How to run](#10-how-to-run)
11. [Repository structure](#11-repository-structure)

**Project plan and verified checklists**

- [Requirements and scope](#requirements-and-scope)
- [Problem formulation and proposed approach](#problem-formulation-and-proposed-approach)
- [Team responsibilities](#team-responsibilities)
- [Implementation checklist](#implementation-checklist)
- [Experiment and evaluation checklist](#experiment-and-evaluation-checklist)
- [Mathematics and complexity checklist](#mathematics-and-complexity-checklist)
- [Report and submission checklist](#report-and-submission-checklist)
- [Reproducibility](#reproducibility)
- [Milestones and completion rules](#milestones-and-completion-rules)

---

## 1. Overview and problem

**Problem.** Given $n$ cities and travel costs $d(i,j)$, find a closed tour that visits every city exactly once and returns to the start, minimising

$$C(\pi) = \sum_{k=0}^{n-2} d(\pi_k, \pi_{k+1}) + d(\pi_{n-1}, \pi_0).$$

**Dataset.** The matrix `data/raw/tsp_data_100_distance_matrix.csv` was supplied with the PUSL2099 C1 brief as *"one possible instance"*. The brief gives no units, so costs are treated as dimensionless travel costs. It has 100 cities (`City_0`–`City_99`). It is symmetric, with a zero diagonal and no missing values; off-diagonal costs range from 0.63 to 126.80 (mean 53.60). The costs are **not Euclidean**: there are 113 triangle-inequality violations, kept as supplied. On the full instance, Nearest Neighbour (NN) from city 0 gives a tour of **991.46**, improved by 2-opt to **831.64**.

**Why an MLP.** The coursework asks for an MLP classifier and a comparison of optimizers that train it. We build a tour one decision at a time: at each step the MLP sees the current routing state and **classifies which city to visit next**. This turns a combinatorial problem into supervised multi-class classification with measurable accuracy and loss, which is exactly what an optimizer comparison needs. Route quality is then measured separately, by decoding complete tours and comparing their cost with NN and NN + 2-opt. Masking already-visited cities makes every decoded tour valid by construction. The goal is to study optimizer behaviour on a realistic learning task, not to beat dedicated TSP solvers.

## 2. Data pipeline

*Member 1 (Bhagya): `src/data/data_pipeline.py`; full description in [data/README.md](data/README.md).*

| Step | What happens |
| --- | --- |
| Instances | 500 sub-problems of **20 cities**, each sampled without replacement from the 100-city matrix (seed 42) |
| Labels | Each instance is solved by **NN + 2-opt**. The tour is rotated to start at local city 0 and given one canonical direction (`tour[1] < tour[-1]`), so equivalent tours never give conflicting labels |
| Samples | Each tour yields 19 decision steps; the label is the next city (class 0–19) |
| Features ($3n = 60$) | One-hot current city (20) + visited mask (20) + distances from the current city divided by the instance's maximum distance (20) |
| Split | **By instance** before step decomposition: 350 / 75 / 75 instances → **6,650 / 1,425 / 1,425** samples. Test distance matrices and reference tours are kept for route evaluation |
| Audit | `audit_matrix` checks shape, missing, non-finite and negative values, symmetry, zero diagonal, range and duplicate cities; all pass on the supplied matrix |
| Preprocessing | Fitted **per instance only** (divide by that instance's maximum), so no statistic crosses instances or splits; the fitted scale factors are saved as `train_scale` / `val_scale` / `test_scale` |
| Ties and sizes | NN and decoding break ties by the lowest city index; supported instance size $3 \le n \le 100$ |
| Label quality | Checked against exact Held-Karp optima on the 75 test instances: NN + 2-opt labels are **2.08% above optimal** on average and optimal on 42.7% of instances |

## 3. Model architecture and system pipeline

*Member 2 (Zaid): `src/models/`, `src/routing/`; full derivation in [docs/member2_mlp_architecture.md](docs/member2_mlp_architecture.md).*

| Layer | Shape | Activation | Initialisation | Parameters |
| --- | --- | --- | --- | ---: |
| Input | 60 | - | - | - |
| Hidden 1 | 60 → 128 | ReLU | He normal | 7,808 |
| Hidden 2 | 128 → 64 | ReLU | He normal | 8,256 |
| Output | 64 → 20 | logits | Xavier uniform | 1,300 |
| **Total** | | | | **17,364** (17,152 weights + 212 biases) |

The loss is **softmax cross-entropy**, computed with the log-sum-exp trick for numerical stability. It fits the target because the next city is exactly one of 20 mutually exclusive classes. Softmax turns the logits into a probability distribution over those classes, and cross-entropy is the negative log-likelihood of the reference city under that distribution, so minimising it is maximum-likelihood training of a categorical model. The masked decoder then reuses those probabilities directly to rank valid next cities. Its gradient with respect to the logits is $(\hat p - \text{onehot}(y))/B$, and backpropagation passes it through every dense layer. Decoding is **masked greedy**: visited cities (and invalid edges) get logit $-\infty$, the argmax is taken, and the finished tour is checked by `validate_tour`.

### System pipeline

```mermaid
flowchart LR
    subgraph DATA["Data · src/data"]
        A["100-city distance matrix"] --> B["500 × 20-city instances<br/>NN + 2-opt reference tours"]
        B --> C["60-feature samples<br/>split by instance 350/75/75"]
    end
    subgraph MODEL["Model · src/models"]
        D["MLP 60-128-64-20<br/>ReLU + softmax cross-entropy"]
    end
    subgraph OPT["Optimizers · src/optimizers"]
        E["SGD · Momentum · AdaGrad<br/>RMSprop · Adam"]
    end
    subgraph TRAIN["Trainer · src/training"]
        F["Seeded mini-batches<br/>best-validation checkpoint<br/>perf_counter epoch timing"]
    end
    subgraph EXP["Experiments · experiments/"]
        G["Baseline run<br/>seeds 42 43 44"]
        H["Equal-budget LR tuning<br/>seed 0, validation only"]
        I["Tuned run<br/>seeds 42 43 44"]
    end
    subgraph EVAL["Evaluation · src/routing, src/evaluation"]
        J["Test accuracy<br/>used once per run"]
        K["Masked greedy decoding<br/>tour validity and cost"]
        L["Tables and charts<br/>results/"]
        M["Exact Held-Karp optima<br/>optimality gap"]
    end
    C --> F
    D --> F
    E --> F
    F --> G
    F --> H
    H --> I
    G --> J
    I --> J
    J --> K
    K --> L
    K --> M
    M --> L
```

## 4. The five optimizers

*Member 3 (Monishan): `src/optimizers/`; full maths, hand calculation and memory analysis in [docs/member3_optimizers.md](docs/member3_optimizers.md).*

Each optimizer takes `model.parameters()` (pairs of parameter and gradient arrays), keeps its own state for each parameter, and updates the weights **in place** in `step()`. $g$ is the mini-batch gradient, $\eta$ the learning rate, $\epsilon = 10^{-8}$, and all operations are element-wise.

| Optimizer | Update rule | State | Extra memory ($P$ = 17,364) | Baseline $\eta$ | Tuned $\eta$ |
| --- | --- | --- | --- | ---: | ---: |
| SGD | $w \leftarrow w - \eta g$ | none | 0 | 0.05 | 0.05 |
| Momentum ($\beta = 0.9$) | $v \leftarrow \beta v + g$; $\ w \leftarrow w - \eta v$ | $v$ | $1P$ = 17,364 floats (136 KiB) | 0.05 | 0.005 |
| AdaGrad | $G \leftarrow G + g^2$; $\ w \leftarrow w - \eta g / (\sqrt{G} + \epsilon)$ | $G$ | $1P$ = 17,364 floats (136 KiB) | 0.05 | 0.015 |
| RMSprop ($\rho = 0.9$) | $s \leftarrow \rho s + (1-\rho) g^2$; $\ w \leftarrow w - \eta g / (\sqrt{s} + \epsilon)$ | $s$ | $1P$ = 17,364 floats (136 KiB) | 0.001 | 0.0003 |
| Adam ($\beta_1 = 0.9$, $\beta_2 = 0.999$) | $m \leftarrow \beta_1 m + (1-\beta_1) g$; $\ v \leftarrow \beta_2 v + (1-\beta_2) g^2$; $\ \hat m = m/(1-\beta_1^t)$; $\ \hat v = v/(1-\beta_2^t)$; $\ w \leftarrow w - \eta \hat m / (\sqrt{\hat v} + \epsilon)$ | $m$, $v$, $t$ (from 1) | $2P$ = 34,728 floats (271 KiB) + counter | 0.001 | 0.0003 |

All five update rules are checked against a two-step hand calculation ($w_0 = 1$, $g = 0.5$, $\eta = 0.1$: SGD 0.90, Momentum 0.855, AdaGrad 0.829289, RMSprop 0.454357, Adam 0.800000) in `tests/test_optimizers.py`.

## 5. Experiment methodology

| Control | How it is enforced |
| --- | --- |
| Same initial weights | For each seed one `MLP(seed)` is built, `w0 = model.get_weights()` is saved, and every optimizer run starts with `set_weights(w0)` |
| Clean optimizer state | A brand-new optimizer object is created for every run |
| Same batches | `train()` creates its own `default_rng(seed)` that only shuffles the batches, so all five optimizers see identical mini-batches in the same order (tested in `tests/test_trainer.py`) |
| Same budget | 50 epochs, batch size 64 (104 updates per epoch), same data, split, architecture and loss |
| Seeds | **42, 43, 44**. Each seed sets both `w0` and the batch order; results are reported as mean ± sample std (ddof = 1) |
| Run order | The order of the five optimizers is shuffled per seed (recorded in `manifest.json`), so drift in machine speed is not always charged to the same optimizer |
| Learning rates | **Baseline:** a conventional rate per family (0.05 for SGD/Momentum/AdaGrad, 0.001 for RMSprop/Adam). **Tuned:** equal budget of **5 rates per optimizer** (×0.03, ×0.1, ×0.3, ×1, ×3 of the baseline), selected on **validation accuracy only** with a separate **tuning seed 0**, then rerun with seeds 42/43/44 |
| Checkpoint | Weights from the epoch with the **best validation accuracy** are kept (earliest epoch on ties) |
| Test set | `train()` has no test argument; the test split is evaluated **once per run** on the best checkpoint, then the 75 test instances are decoded into tours |
| Timing | `time.perf_counter()` around the training loop only (shuffle, forward, backward, `step()`), excluding evaluation |

Identical learning rates would **not** be a fair setting. Momentum's effective step is $\eta/(1-\beta) = 10\eta$, Adam and RMSprop take steps of about $\eta$ regardless of the gradient's scale, and AdaGrad's step shrinks over time. That is why the baseline uses family defaults and the tuned run gives every optimizer the same search budget.

## 6. Results

All numbers come from the saved result files and are mean ± sample std over seeds 42, 43 and 44. Test accuracy is next-city classification accuracy on 1,425 test samples. Tour metrics are averaged over the 75 held-out 20-city test instances, where **Nearest Neighbour averages 451.32** and the **NN + 2-opt reference averages 393.09**. Gap = $100 \cdot (C_\text{model} - C_\text{ref}) / C_\text{ref}$.

### 6.1 Baseline run (`results/`)

| Optimizer      |    LR | Test acc (%) | Best val acc (%) |  Best epoch | Final train loss |  Epoch time (s) | Valid tours (%) | Mean tour cost | Gap vs ref (%) |
| -------------- | ----: | -----------: | ---------------: | ----------: | ---------------: | --------------: | --------------: | -------------: | -------------: |
| SGD            |  0.05 | 69.01 ± 1.13 |     68.91 ± 0.25 |  46.3 ± 4.0 |    0.618 ± 0.013 | 0.2116 ± 0.0223 |           100.0 |  490.71 ± 1.29 |   24.97 ± 0.32 |
| SGD + Momentum |  0.05 | 60.23 ± 1.18 |     61.54 ± 0.78 |  25.0 ± 6.1 |    0.257 ± 0.011 | 0.2181 ± 0.0067 |           100.0 |  529.56 ± 3.04 |   34.94 ± 0.71 |
| AdaGrad        |  0.05 | 67.51 ± 0.19 |     67.72 ± 0.49 | 29.7 ± 16.3 |    0.329 ± 0.015 | 0.2338 ± 0.0143 |           100.0 |  495.85 ± 9.20 |   26.26 ± 2.30 |
| RMSprop        | 0.001 | 69.31 ± 0.11 |     70.74 ± 0.25 |  29.3 ± 3.1 |    0.532 ± 0.007 | 0.2287 ± 0.0097 |           100.0 |  483.22 ± 2.77 |   23.09 ± 0.72 |
| Adam           | 0.001 | 70.69 ± 0.73 |     71.16 ± 0.35 |  35.3 ± 6.5 |    0.495 ± 0.009 | 0.2154 ± 0.0082 |           100.0 |  479.55 ± 4.91 |   22.06 ± 1.27 |

### 6.2 Equal-budget learning-rate tuning (`results/tuned/tuning/`)

Best validation accuracy for each tried learning rate (tuning seed 0, 50 epochs). Every selected rate lies inside its grid.

| Optimizer      |          x0.03 |           x0.1 |           x0.3 |            x1 |            x3 | Selected LR |
| -------------- | -------------: | -------------: | -------------: | ------------: | ------------: | ----------: |
| SGD            | 0.0015: 17.75% |  0.005: 36.77% |  0.015: 68.77% |  0.05: 69.47% |  0.15: 64.70% |        0.05 |
| SGD + Momentum | 0.0015: 68.35% |  0.005: 71.16% |  0.015: 66.04% |  0.05: 59.93% |  0.15: 63.23% |       0.005 |
| AdaGrad        | 0.0015: 35.51% |  0.005: 63.37% |  0.015: 73.26% |  0.05: 69.12% |  0.15: 65.33% |       0.015 |
| RMSprop        |  3e-05: 27.86% | 0.0001: 53.47% | 0.0003: 71.16% | 0.001: 70.53% | 0.003: 65.54% |      0.0003 |
| Adam           |  3e-05: 30.11% | 0.0001: 57.33% | 0.0003: 71.58% | 0.001: 71.16% | 0.003: 67.93% |      0.0003 |

### 6.3 Tuned run (`results/tuned/`)

| Optimizer      |     LR | Test acc (%) | Best val acc (%) |  Best epoch | Final train loss |  Epoch time (s) | Valid tours (%) | Mean tour cost | Gap vs ref (%) |
| -------------- | -----: | -----------: | ---------------: | ----------: | ---------------: | --------------: | --------------: | -------------: | -------------: |
| SGD            |   0.05 | 69.01 ± 1.13 |     68.91 ± 0.25 |  46.3 ± 4.0 |    0.618 ± 0.013 | 0.2208 ± 0.0135 |           100.0 |  490.71 ± 1.29 |   24.97 ± 0.32 |
| SGD + Momentum |  0.005 | 70.95 ± 0.07 |     70.46 ± 0.60 | 31.3 ± 10.0 |    0.591 ± 0.010 | 0.2195 ± 0.0013 |           100.0 |  481.40 ± 2.85 |   22.62 ± 0.83 |
| AdaGrad        |  0.015 | 72.87 ± 0.47 |     72.12 ± 0.53 |  42.7 ± 6.1 |    0.598 ± 0.007 | 0.2332 ± 0.0163 |           100.0 |  474.87 ± 7.96 |   20.94 ± 1.98 |
| RMSprop        | 0.0003 | 71.04 ± 0.32 |     71.30 ± 0.83 |  48.0 ± 2.6 |    0.723 ± 0.011 | 0.2333 ± 0.0009 |           100.0 |  484.87 ± 3.35 |   23.42 ± 0.93 |
| Adam           | 0.0003 | 72.40 ± 0.80 |     71.88 ± 0.64 |  49.3 ± 1.2 |    0.669 ± 0.008 | 0.2335 ± 0.0159 |           100.0 |  479.87 ± 4.20 |   22.22 ± 1.11 |

### 6.4 Baseline vs tuned

| Optimizer      | Baseline LR | Tuned LR | Baseline test acc (%) | Tuned test acc (%) | Baseline tour cost | Tuned tour cost | Baseline gap (%) | Tuned gap (%) |
| -------------- | ----------: | -------: | --------------------: | -----------------: | -----------------: | --------------: | ---------------: | ------------: |
| SGD            |        0.05 |     0.05 |          69.01 ± 1.13 |       69.01 ± 1.13 |      490.71 ± 1.29 |   490.71 ± 1.29 |     24.97 ± 0.32 |  24.97 ± 0.32 |
| SGD + Momentum |        0.05 |    0.005 |          60.23 ± 1.18 |       70.95 ± 0.07 |      529.56 ± 3.04 |   481.40 ± 2.85 |     34.94 ± 0.71 |  22.62 ± 0.83 |
| AdaGrad        |        0.05 |    0.015 |          67.51 ± 0.19 |       72.87 ± 0.47 |      495.85 ± 9.20 |   474.87 ± 7.96 |     26.26 ± 2.30 |  20.94 ± 1.98 |
| RMSprop        |       0.001 |   0.0003 |          69.31 ± 0.11 |       71.04 ± 0.32 |      483.22 ± 2.77 |   484.87 ± 3.35 |     23.09 ± 0.72 |  23.42 ± 0.93 |
| Adam           |       0.001 |   0.0003 |          70.69 ± 0.73 |       72.40 ± 0.80 |      479.55 ± 4.91 |   479.87 ± 4.20 |     22.06 ± 1.27 |  22.22 ± 1.11 |

### 6.5 Charts (tuned run)

Mean across seeds 42/43/44, with a shaded ± std band. The matching baseline charts are in [`results/figures/`](results/figures/).

**Validation accuracy vs epochs**

![Validation accuracy vs epochs, tuned run](results/tuned/figures/accuracy_vs_epochs.png)

**Training and validation loss vs epochs**

![Training and validation loss vs epochs, tuned run](results/tuned/figures/loss_vs_epochs.png)

**Decoded tour cost vs Nearest Neighbour and reference**

![Mean decoded tour cost per optimizer, tuned run](results/tuned/figures/route_cost.png)

**Training time per epoch**

![Training time per epoch, tuned run](results/tuned/figures/epoch_time.png)

### 6.6 Exact optimality check (`results/tuned/exact/`)

All 75 held-out test instances were solved exactly with Held-Karp dynamic programming (`src/routing/exact.py`, ≈ 1 s per instance), giving the true optimality gap of each tour source. Model rows are the tuned checkpoints, mean ± std over seeds 42/43/44. The baseline checkpoints are in `results/exact/`.

| Tours | Mean tour cost | Mean gap vs optimum (%) | Optimal tours (%) |
| --- | ---: | ---: | ---: |
| Exact optimum (Held-Karp) | 385.01 | 0.00 | 100.0 |
| Nearest Neighbour | 451.32 | 17.15 | 0.0 |
| NN + 2-opt reference labels | 393.09 | 2.08 | 42.7 |
| MLP + SGD | 490.71 ± 1.29 | 27.44 ± 0.31 | 0.0 |
| MLP + SGD + Momentum | 481.40 ± 2.85 | 25.04 ± 0.81 | 0.0 |
| MLP + AdaGrad | 474.87 ± 7.96 | 23.32 ± 2.05 | 0.0 |
| MLP + RMSprop | 484.87 ± 3.35 | 25.87 ± 0.93 | 0.0 |
| MLP + Adam | 479.87 ± 4.20 | 24.62 ± 1.11 | 0.0 |

## 7. Key findings

1. **The learning rate matters more than the optimizer.** With family-default rates the test-accuracy spread is 10.5 points (60.23–70.69%). After equal-budget tuning it shrinks to 3.9 points (69.01–72.87%).
2. **Momentum's baseline last place came from its step size.** At $\eta = 0.05$ its effective step $\eta/(1-\beta)$ is 0.5. It overfits (baseline validation loss rises from ≈ 1.3 at epoch 10 to ≈ 2.4 at epoch 50) and reaches only 60.23%. Tuning picks $\eta = 0.005$, an effective step of **0.05, exactly SGD's best rate**. Momentum then reaches **70.95 ± 0.07%**, about 2 points above SGD, with the smallest spread across seeds.
3. **AdaGrad and Adam are joint best after tuning:** AdaGrad 72.87 ± 0.47% and Adam 72.40 ± 0.80%, within one standard deviation of each other. AdaGrad learns fastest early (56.6% mean validation accuracy at epoch 6, while the others are at 30–36%).
4. **Adam and RMSprop are still improving at epoch 50.** Their best epochs average 49.3 and 48.0, and Adam's mean validation accuracy rises 67.4% → 69.9% → 71.5% at epochs 30/40/50. Their tuned ranking is limited by the 50-epoch budget.
5. **Every tour is valid, but the model's tours are worse than Nearest Neighbour.** Masked decoding gives 100% valid tours for all 30 trained models. Yet even the best tuned model (AdaGrad, 474.87) is 5.2% longer than plain Nearest Neighbour (451.32), 20.9% longer than the reference and **23.3% above the exact optimum** (385.01). None of the 1,125 decoded test tours is optimal. About 71–73% per-step accuracy is not enough: one wrong step sends the rest of the greedy tour onto a different path.
6. **The labels are not the bottleneck.** The NN + 2-opt reference labels are only 2.08% above optimal and exactly optimal on 32 of 75 instances, so the gap comes from imitating them step by step, not from the labels themselves.
7. **Epoch time hardly depends on the optimizer.** All five take 0.21–0.23 s per epoch, and machine-speed drift between seeds (up to ≈ 23%) is larger than the differences between optimizers. This matches the complexity analysis: an optimizer step costs $O(P)$ once per batch, while forward and backward passes cost $O(BW)$, about 64 times more.

## 8. Complexity

$P$ = 17,364 parameters, $W$ = 17,152 dense weights, $B$ = 64, $N$ = 6,650 training samples, $\lceil N/B \rceil$ = 104 updates per epoch.

| Optimizer | Time per update | Element-wise ops per weight (approx.) | Extra state memory | Extra floats | Extra bytes (float64) |
| --- | --- | ---: | --- | ---: | ---: |
| SGD | $O(P)$ | 2 | none | 0 | 0 |
| Momentum | $O(P)$ | 4 | $1P$ | 17,364 | 138,912 |
| AdaGrad | $O(P)$ | 7 | $1P$ | 17,364 | 138,912 |
| RMSprop | $O(P)$ | 9 | $1P$ | 17,364 | 138,912 |
| Adam | $O(P)$ | ~14 | $2P$ + step counter | 34,728 | 277,824 |

| Operation | Time | Notes |
| --- | --- | --- |
| Forward pass (one batch) | $O(BW)$ | dominated by the three matrix multiplications |
| Backward pass (one batch) | $O(BW)$ | weight gradients and input gradients per layer |
| One epoch | $O(NW + \lceil N/B \rceil \cdot c_\text{opt} P)$ | the optimizer term is about $B$ times smaller than the forward/backward term |
| Decoding one tour | $O(nW + n^2)$ | $n - 1$ single-sample forward passes plus masking |

**Stages outside training** (per 20-city instance; measured means over the 75 test instances, `results/tuned/exact/timing.json`):

| Stage | Time complexity | Measured (ms) |
| --- | --- | ---: |
| Feature building | $O(n^2)$ | 0.12 |
| Nearest Neighbour | $O(n^2)$ | 0.05 |
| 2-opt | $O(n^2)$ per improvement pass | 0.38 |
| Model decoding | $O(nW + n^2)$ | 0.70 |
| Exact Held-Karp | $O(n^2 2^n)$ time, $O(n 2^n)$ memory | 971 |

Everything except Held-Karp costs under a millisecond per instance, compared with ≈ 220 ms per training epoch. Held-Karp is exponential, which is why it only validates 20-city instances and heuristics generate the labels.

Derivations: [docs/member2_mlp_architecture.md §2.6](docs/member2_mlp_architecture.md) (forward, backward, decoding) and [docs/member3_optimizers.md §3.3 and §3.8](docs/member3_optimizers.md) (optimizer updates and the stages outside training).

## 9. Limitations

- **Fixed instance size.** The model has 60 inputs and 20 outputs, so it **cannot decode the full 100-city instance** directly. The 100-city matrix is used only as the source of the sub-problems and for the NN / 2-opt baseline.
- **Heuristic labels.** Labels come from NN + 2-opt, not optimal tours (2.08% above optimal on average). Accuracy measures agreement with this heuristic, not optimality.
- **Shared geography.** Every instance is drawn from the same 100 cities. Splitting by instance prevents tour leakage, but test instances reuse cities and edges seen in training.
- **Limited tuning.** Only the learning rate was tuned (5 values, one tuning seed). $\beta$, $\rho$, $\epsilon$, batch size and epochs were fixed, and the 50-epoch budget cuts Adam and RMSprop short.
- **Few seeds.** Three seeds give rough uncertainty estimates; no significance tests are claimed.
- **Timing.** Times come from a single laptop CPU, where machine drift exceeds the differences between optimizers, and absolute times depend on the numpy/BLAS build (≈ 3× faster with the pinned numpy 2.5.3; see [Reproducibility](#reproducibility)).
- **Greedy decoding.** There is no beam search or 2-opt post-processing of the model's tours.
- **Environment.** The full project was reproduced on Linux in a clean virtual environment with the pinned versions. A rerun on Windows by another team member is still outstanding.

## 10. How to run

Run everything from the repository root (Windows, Linux or macOS; all paths use `pathlib`).

```bash
# 1. Install the pinned dependencies (numpy, pandas, matplotlib)
pip install -r requirements.txt

# 2. Build the dataset -> data/processed/processed.npz
python src/data/data_pipeline.py

# 3. Run all unit tests (37 tests: data pipeline, model, decoder, exact solver, optimizers, trainer, experiment helpers)
python -m unittest discover -s tests -v

# 4. Smoke tests (3 epochs, seed 42; written to results/quick/, which git ignores)
python experiments/run_optimizers.py --quick
python experiments/tune_learning_rates.py --quick

# 5. Baseline benchmark: 5 optimizers x seeds 42 43 44 x 50 epochs, batch 64 -> results/
python experiments/run_optimizers.py

# 6. Equal-budget tuning (5 learning rates each, validation only, seed 0),
#    then the tuned benchmark with seeds 42 43 44 -> results/tuned/
python experiments/tune_learning_rates.py

# 7. Charts and tables for both runs
python experiments/make_charts.py
python experiments/make_charts.py --results-dir results/tuned

# 8. Exact optimality check of labels and model tours (Held-Karp, about 1 minute each)
python experiments/validate_exact.py                          # tuned checkpoints   -> results/tuned/exact/
python experiments/validate_exact.py --results-dir results    # baseline checkpoints -> results/exact/
```

The exact check decodes with the saved `best_weights.npz` checkpoints, so run steps 5 and 6 first. `python experiments/validate_exact.py --quick` solves only 5 instances (written to `results/quick/exact/`).

Useful options (see `--help` on each script): `--epochs`, `--batch-size`, `--seeds`, `--optimizers`, `--lr-sgd`, `--lr-momentum`, `--lr-adagrad`, `--lr-rmsprop`, `--lr-adam`, `--output-dir`, `--label` (`run_optimizers.py`), and `--grid-factors`, `--tuning-seed` (`tune_learning_rates.py`).

**Outputs per run** (`results/<optimizer>_seed<n>/`, or the same under `results/tuned/`):

| File | Contents |
| --- | --- |
| `config.json` | experiment label, all hyperparameters, seed, epochs, batch size, model size, rules, Python/NumPy versions, platform, UTC timestamp |
| `metrics.csv` | `epoch, train_loss, val_loss, val_acc, epoch_time_s` |
| `routing.json` | valid-tour rate, mean model / NN / reference cost, gap, per-instance costs |
| `best_weights.npz` | best-validation checkpoint (git-ignored; regenerated by the commands above) |

Aggregates: `summary.csv`, `routing_summary.csv`, `all_runs.csv`, `manifest.json` (exact command, run list, per-seed run order), `figures/*.png`, `tables/*.csv|md`; plus `results/tuned/tuning/` (`tuning_results.csv`, `selected_lrs.json`, `tuning_table.md`) and `exact/` (`optimality_summary.csv|md`, `optimality_per_instance.csv`, `model_tours_vs_optimal.csv`, `timing.json`).

## 11. Repository structure

```text
neuroroute-mlp/
├── README.md
├── requirements.txt                 # numpy, pandas, matplotlib (pinned)
├── .gitignore                       # ignores processed data, checkpoints and results/quick/
├── data/
│   ├── README.md                    # formulation, audit, provenance, preprocessing, ties, label quality (Member 1)
│   ├── raw/tsp_data_100_distance_matrix.csv
│   └── processed/                   # processed.npz (generated, git-ignored)
├── src/
│   ├── data/data_pipeline.py        # instances, NN + 2-opt labels, features, split (Member 1)
│   ├── models/                      # activations, DenseLayer, softmax cross-entropy, MLP (Member 2)
│   ├── routing/decoder.py           # masked decoding, tour validation and cost (Member 2)
│   ├── routing/exact.py             # exact Held-Karp solver for n <= 20 (Member 3)
│   ├── optimizers/                  # base, sgd, momentum, adagrad, rmsprop, adam (Member 3)
│   ├── training/trainer.py          # seeded mini-batch trainer, checkpointing, timing (Member 3)
│   └── evaluation/reporting.py      # seed aggregation and table formatting (Member 3)
├── experiments/
│   ├── run_optimizers.py            # controlled five-optimizer benchmark (Member 3)
│   ├── tune_learning_rates.py       # equal-budget learning-rate tuning (Member 3)
│   ├── make_charts.py               # matplotlib charts and CSV/markdown tables (Member 3)
│   └── validate_exact.py            # optimality gap vs Held-Karp, stage timings (Member 3)
├── tests/
│   ├── test_data_pipeline.py        # audit, per-instance preprocessing, ties, size limits
│   ├── test_mlp.py                  # model, loss, gradients, decoder (Member 2)
│   ├── test_exact.py                # Held-Karp vs brute force (Member 3)
│   ├── test_optimizers.py           # hand calculation, bowl, in-place, reset, Adam bias (Member 3)
│   ├── test_trainer.py              # batches, checkpointing, reproducibility (Member 3)
│   └── test_experiments.py          # run order, LR grid, LR selection (Member 3)
├── docs/
│   ├── decisions.md                 # shared decision log
│   ├── member2_mlp_architecture.md  # MLP maths and complexity (Member 2)
│   └── member3_optimizers.md        # optimizer maths, complexity, methodology, results (Member 3)
└── results/
    ├── <optimizer>_seed<n>/         # baseline runs: config.json, metrics.csv, routing.json
    ├── summary.csv, routing_summary.csv, all_runs.csv, manifest.json
    ├── figures/, tables/, exact/    # baseline charts, tables and exact optimality check
    └── tuned/                       # tuned runs, tuning/ grid results, figures/, tables/, exact/
```

---

# Project plan and verified checklists

The sections below are the team's original coursework plan. A box is ticked only when the repository contains the evidence named next to it.

## Requirements and scope

This plan uses the supplied **PUSL2099 Coursework Guidelines (Provisional)(1).pdf**, particularly printed pages 2-4 and the assessment rubric, together with the project concept image. The guidelines and concept image were reviewed during planning and are not currently included in this repository. The separate final project proposal and dataset are pending review. Lecturer requirements take precedence over the concept image and the recommendations below.

**Checklist labels:** **[Required]** means explicitly requested by the supplied coursework guidelines; **[Recommended]** means a proposed quality or correctness measure; **[Confirm]** means an unresolved decision or ambiguity. All boxes must be backed by evidence before being checked.

### Coursework requirements

- [x] **[Required]** Implement an MLP classification network with an input layer matching the features, at least one nonlinear hidden layer, and an output layer for route decisions (`src/models/mlp.py`, `src/models/layers.py`, `src/models/activations.py`).
- [x] **[Required]** Implement forward propagation and loss calculation, with a functioning training pipeline (`src/models/losses.py`, `MLP.forward`/`backward`; mini-batch training loop `src/training/trainer.py` and runner `experiments/run_optimizers.py`; `tests/test_trainer.py`; awaiting teammate review).
- [x] **[Required]** Implement or configure all five optimizers: SGD, Momentum SGD, Adam, RMSprop, and AdaGrad (from scratch in `src/optimizers/`; verified by `tests/test_optimizers.py`; awaiting teammate review).
- [x] **[Required]** Compare optimizers using identical epoch counts, batch sizes, and initial weights (`experiments/run_optimizers.py`: per-seed `w0` restored with `set_weights`, fresh optimizer per run, seeded batch order; `results/<optimizer>_seed<n>/config.json`; awaiting teammate review).
- [x] **[Required]** Record classification success rate, loss across epochs, and training time per epoch (`results/<optimizer>_seed<n>/metrics.csv`, `results/summary.csv`; awaiting teammate review).
- [x] **[Required]** Produce combined success-rate-versus-epochs and loss-versus-epochs charts (`experiments/make_charts.py` → `results/figures/accuracy_vs_epochs.png`, `results/figures/loss_vs_epochs.png`; awaiting teammate review).
- [x] **[Required]** Explain the MLP mathematically, including loss and feature preprocessing (`data/README.md`, `docs/member2_mlp_architecture.md`).
- [x] **[Required]** Analyze forward-pass, backward-pass, and optimizer-update complexity (forward/backward/decoding in `docs/member2_mlp_architecture.md`; per-optimizer update time/memory in `docs/member3_optimizers.md` §3.3; awaiting teammate review).
- [ ] **[Required]** Submit source code and an academic PDF report, including the required appendices.

The rubric's highest band emphasizes modular code, comprehensive benchmarking, and deep critical evaluation of convergence and trade-offs. It explicitly states that higher MLP accuracy does not automatically earn higher marks. This checklist supports that standard; it cannot guarantee a particular grade.

### Decisions requiring confirmation

- [ ] **[Confirm]** Review the final proposal, actual dataset, latest brief, deadline, and any report length or formatting rules.
- [ ] **[Confirm]** Resolve the guideline's screenshot wording: it requests “final sorted output” for a small input such as `n=100` and elapsed-time evidence such as `n=100,000`, although the primary task is routing. Ask the lecturer what output and what definition of `n` apply; retain the requirement until clarified.
- [ ] **[Confirm]** Confirm the expected balance of original implementation and library use. Task 2 permits implementing or configuring optimizers, while general guidance requires the core algorithm to be demonstrably the group's own work.
- [ ] **[Confirm]** Confirm the route classification target, label-generation method, and any required handling of variable city counts.

**Brief inconsistency:** deliverable Section B lists four optimizer names, but Task 2 explicitly requires five. This project will include Momentum SGD throughout implementation, charts, tables, and analysis.

## Problem formulation and proposed approach

### Routing objective

Given cities `V = {0, ..., n-1}` and travel costs `d(i,j)`, construct a tour that visits each city exactly once and returns to its starting city. For a permutation `π` of the cities, minimize:

```text
C(π) = sum(d(π[k], π[k+1]), k = 0 ... n-2) + d(π[n-1], π[0])
```

The final dataset specification must state whether costs are Euclidean or supplied, symmetric or asymmetric, and whether every pair of cities is connected. Do not silently replace supplied costs with Euclidean distances.

### Proposed MLP-to-tour design — pending dataset and proposal review

1. Represent a routing state using the current city, start city, visited-city mask, and relevant coordinate or distance features.
2. Train an MLP to classify the next city, using documented reference decisions as labels.
3. Mask visited cities during decoding, choose a valid next city, and repeat until all cities have been visited.
4. Return to the start, validate the tour, and calculate its total cost.
5. Compare classification decisions and completed tours separately.

A fixed-size output assumes a fixed number and consistent ordering of cities. Supporting other sizes requires an explicitly designed representation or separate models. Invalid-edge handling must also be defined if the graph is incomplete.

**Label quality matters:** exact solutions on small instances can supply optimal reference tours; a heuristic supplies heuristic labels. Imitating a heuristic does not establish optimality. Record tie-breaking rules for equally good decisions and tour direction/start equivalences where applicable.

**Generalization matters:** the brief says the given dataset contains one possible instance. Splitting states from one tour into train and test sets does not demonstrate performance on unseen routing instances. If synthetic instances are generated, document their distribution and split by original instance before producing related states or augmentations. If only one instance is used, state that limitation clearly.

The implemented version of this design, with its modules, is shown in the [system pipeline diagram](#system-pipeline).

## Team responsibilities

The allocations below follow the supplied concept image. Each member owns implementation evidence and the corresponding report explanation; integration and final review are shared.

| Member | Lead responsibility | Expected deliverables |
| --- | --- | --- |
| **1 — Bhagya** | Data and problem formulation | Dataset audit, preprocessing, features, labels, split manifest, formal TSP definition |
| **2 — Zaid** | MLP model implementation | Modular network, activations, forward/backward propagation, loss, decoding integration, mathematical explanation |
| **3 — Monishan** | Optimizer implementation | Five optimizers, update equations, controlled training runner, configurations, checkpoints and logs |
| **4 — Sathish** | Evaluation, analysis and reporting | Metrics, comparative charts, route evaluation, complexity synthesis, integrated report and screenshot evidence |

### Member 1 — Bhagya

- [x] Audit dataset origin, schema, city counts, units, missing values, duplicates, and invalid costs (origin, schema and units in `data/README.md` §1.5; `audit_matrix` in `src/data/data_pipeline.py` checks missing, non-finite, negative, symmetry, diagonal, range and duplicates; verified by `tests/test_data_pipeline.py`).
- [x] Define input, output, objective, assumptions, constraints, and classification target (`data/README.md` §1.1).
- [x] Design features and labels jointly with Zaid; document the reference solver or heuristic (60-feature state and NN + 2-opt labels in `make_instances`/`tour_to_samples`, `src/data/data_pipeline.py`; documented in `data/README.md` §1.3).
- [x] Create reproducible training, validation, and test partitions without instance leakage (instance-level 350/75/75 split with `SEED = 42` in `build_dataset`; rerunning `python src/data/data_pipeline.py` reproduces 6,650/1,425/1,425 samples).
- [x] Fit preprocessing on training data only and save the fitted transformations (the only transformation is fitted per instance, so no statistic crosses instances or splits; scale factors saved as `train_scale`/`val_scale`/`test_scale` in `processed.npz`; policy in `data/README.md` §1.6, proven by `tests/test_data_pipeline.py`).
- [x] Deliver data documentation, generation/preprocessing scripts, and split identifiers (`data/README.md`, `src/data/data_pipeline.py`; split identifiers `train_city_idx`/`val_city_idx`/`test_city_idx` saved in the generated `processed.npz`).
- [x] Write the problem-formulation and preprocessing report sections (drafted in `data/README.md` §1.1–1.4).

### Member 2 — Zaid

- [x] Define input/output dimensions, hidden layers, activations, and initialization (`src/models/mlp.py`, `src/models/layers.py`, `src/models/activations.py`; commits `db5f086`, `796376c`, `1465580`; awaiting teammate review).
- [x] Implement forward propagation, numerically stable classification loss, and backpropagation (`src/models/losses.py`, `src/models/mlp.py`; commits `1d9e810`, `1465580`; awaiting teammate review).
- [x] Expose a consistent parameter/gradient interface for all optimizers (`named_parameters`, `parameters`, `zero_grad`, `get_weights`, `set_weights`, `save_weights`, `load_weights` in `src/models/mlp.py`).
- [x] Implement route decoding with Bhagya and validate visit/return constraints (`src/routing/decoder.py`; commit `cb11075`; awaiting teammate review).
- [x] Check tensor shapes and gradients; demonstrate learning on a small controlled example (`tests/test_mlp.py` — 10/10 passing; commit `253d999`).
- [x] Write the MLP mathematical model and forward/backward complexity derivations (`docs/member2_mlp_architecture.md`; commit `75e93b0`; awaiting teammate review).

### Member 3 — Monishan

- [x] Implement or configure SGD, Momentum SGD, Adam, RMSprop, and AdaGrad (`src/optimizers/` — `base.py`, `sgd.py`, `momentum.py`, `adagrad.py`, `rmsprop.py`, `adam.py`; awaiting teammate review).
- [x] Document update equations, state variables, learning rates, and stability constants (`docs/member3_optimizers.md` §3.1; awaiting teammate review).
- [x] Verify updates on a small hand-calculated example and reset optimizer state between runs (`tests/test_optimizers.py` — two-step hand calculation, w² bowl, in-place, reset and Adam bias-correction tests; table in `docs/member3_optimizers.md` §3.2; `python -m unittest discover -s tests -v` → 37/37 passing).
- [x] Start each optimizer from identical copied weights, using equal epochs and batch sizes (`experiments/run_optimizers.py`; identical batches verified by `tests/test_trainer.py::test_every_optimizer_sees_the_same_batches`).
- [x] Save configurations, seeds, per-epoch metrics, checkpoint selection rules, and timings (`results/<optimizer>_seed<n>/config.json`, `metrics.csv`, `best_weights.npz` (git-ignored), `routing.json`; `results/manifest.json`).
- [x] Explain per-parameter update cost and additional state memory for every optimizer (`docs/member3_optimizers.md` §3.3; awaiting teammate review).
- [x] Write the optimizer and controlled-experiment methodology sections (`docs/member3_optimizers.md` §3.4–3.9, including equal-budget tuning in §3.6–3.7 and the exact optimality check in §3.8; awaiting teammate review).

### Member 4 — Sathish

- [ ] Agree metric definitions and logging format with the other members before experiments.
- [x] Produce combined accuracy/loss curves, timing summaries, and five-optimizer comparison tables (`experiments/make_charts.py` → `results/figures/`, `results/tuned/figures/`, `results/tables/`, `results/tuned/tables/`; coding delivered by Member 3).
- [x] Evaluate route validity and cost independently of classification accuracy (`evaluate_routing` per run → `routing.json`, `results/routing_summary.csv`, `results/tuned/routing_summary.csv`).
- [x] Relate observed convergence, stability, and execution time to optimizer update rules (`docs/member3_optimizers.md` §3.5 and §3.7; README [Key findings](#7-key-findings)).
- [ ] Integrate complexity analysis, limitations, conclusions, and references.
- [ ] Assemble the PDF, all-source-code appendix, screenshots, and complete AI-use log.
- [ ] Coordinate an independent reproduction run and final submission audit.

### Shared ownership

- [ ] Record student IDs and agreed contributions before submission.
- [ ] Review another member's work and retain meaningful commit/review evidence.
- [ ] Ensure every member can explain the full pipeline and their own implementation.
- [x] Record decisions and changed assumptions in a shared decision log (`docs/decisions.md`).

## Implementation checklist

### Data and routing correctness

- [x] **[Recommended]** Store original data separately from generated/processed data and record provenance and permitted use (raw CSV unmodified in `data/raw/`, generated data in git-ignored `data/processed/`; provenance and permitted use in `data/README.md` §1.5).
- [x] **[Recommended]** Validate dimensions, finite values, city indexing, and cost-matrix assumptions (`validate_matrix` in `src/data/data_pipeline.py` prints shape 100×100, 0 NaN, symmetric, zero diagonal, min 0.63 / max 126.8, 0 duplicates; `validate_tour` rejects non-finite or negative edges).
- [x] **[Recommended]** Version generation seeds, feature definitions, normalization parameters, and labels (`N_CITIES`, `N_INSTANCES`, `SEED` constants and feature/label code under version control in `src/data/data_pipeline.py`; per-instance max-distance scaling documented in `data/README.md` §1.3).
- [x] **[Recommended]** Verify route length includes the final return edge (`tour_length` in `src/routing/decoder.py`, tested in `tests/test_mlp.py`).
- [x] **[Recommended]** Check every output visits each city once, returns to the start, and uses valid edges (`validate_tour` and `decode_tour` in `src/routing/decoder.py`).
- [x] **[Recommended]** Handle repeated coordinates, tied decisions, and the documented minimum supported city count (duplicate-city audit, lowest-index tie-breaking in NN and decoding, supported size 3–100 enforced in `build_dataset`; `data/README.md` §1.7; `tests/test_data_pipeline.py`).

### MLP and optimizer correctness

- [x] **[Required]** Complete input, nonlinear hidden, and classification output layers (`src/models/`).
- [x] **[Required]** Explain and implement forward computation and the selected loss (`src/models/losses.py`, `docs/member2_mlp_architecture.md`).
- [x] **[Recommended]** Use stable softmax/cross-entropy for the proposed multiclass next-city target (`SoftmaxCrossEntropyLoss` in `src/models/losses.py`).
- [x] **[Recommended]** Compare analytic gradients with finite differences on a small network (`tests/test_mlp.py`).
- [x] **[Recommended]** Check optimizer update direction, accumulated state, and Adam bias correction (`tests/test_optimizers.py`: hand calculation, w² bowl, Adam first-step bias-correction tests).
- [x] **[Recommended]** Verify training and evaluation modes, batch aggregation, and checkpoint restoration (`tests/test_trainer.py` (full batch coverage, earliest-best checkpoint restored and re-evaluated), `tests/test_mlp.py` (train/eval switch)).
- [x] **[Recommended]** Keep data preparation, model, optimizers, training, decoding, and evaluation modular (separate packages `src/data`, `src/models`, `src/optimizers`, `src/training`, `src/routing`, `src/evaluation`).

## Experiment and evaluation checklist

### Fair comparison protocol

- [x] **[Required]** Use identical epoch counts, batch sizes, and initial weights across all five optimizers (`experiments/run_optimizers.py`; `docs/member3_optimizers.md` §3.4).
- [x] **[Recommended]** Also hold architecture, preprocessing, split, loss, and batch order constant within each comparison (`experiments/run_optimizers.py`; identical batches proven by `tests/test_trainer.py::test_every_optimizer_sees_the_same_batches`).
- [x] **[Recommended]** Reset optimizer state and use the same hardware/software environment (fresh optimizer per run (`tests/test_optimizers.py::TestReset`); versions and platform in every `config.json`).
- [x] **[Recommended]** Publish learning rates and all optimizer-specific parameters; identical learning rates are not inherently equally suitable (`hyperparameters` in every `config.json`, `summary.csv`; rationale in `docs/member3_optimizers.md` §3.4).
- [x] **[Recommended]** If tuning, give each optimizer an equal declared tuning budget, tune only on validation data, and separate tuned results from the controlled baseline (`experiments/tune_learning_rates.py`: 5 rates each, validation only, tuning seed 0; results in separate `results/tuned/`).
- [x] **[Recommended]** Repeat comparisons with multiple paired seeds and report run count, mean, and standard deviation (seeds 42/43/44; `n_seeds`, `_mean`, `_std` columns in `summary.csv`).
- [x] **[Recommended]** Define what epoch timing includes, excluding plotting and report generation consistently (timing rule in `src/training/trainer.py` docstring, every `config.json` and `docs/member3_optimizers.md` §3.4).
- [x] **[Recommended]** Reserve the test partition for final evaluation; use validation for model selection (`train()` takes no test data; test evaluated once per run on the best-validation checkpoint in `run_optimizers.py`).

### Metrics and evidence

| Metric | Purpose | Status |
| --- | --- | --- |
| Validation accuracy by epoch | Required combined success-rate curve | Done: `metrics.csv`, `figures/accuracy_vs_epochs.png` |
| Final validation/test accuracy (%) | Required classification success rate; identify which split is reported | Done: test split, best-validation checkpoint, `summary.csv` |
| Training loss by epoch | Required convergence evidence | Done: `metrics.csv`, `figures/loss_vs_epochs.png` |
| Training time per epoch | Required computational measurement | Done: `metrics.csv`, `figures/epoch_time.png` |
| Valid-tour rate (%) | Recommended constraint correctness | Done: 100% for all runs, `routing_summary.csv` |
| Tour cost | Recommended end-to-end routing performance | Done: `routing.json`, `figures/route_cost.png` |
| Optimality gap (%) on small solvable cases | Recommended comparison with a proven optimum | Done: Held-Karp on all 75 test instances, `exact/optimality_summary.csv` |
| Cost difference from a heuristic baseline | Recommended larger-instance comparison; not an optimality claim | Done: vs NN and NN + 2-opt on 20-city test instances, `routing_summary.csv` |

For positive known optimal cost `C*`, calculate `gap (%) = 100 × (C_model - C*) / C*`. Handle zero-cost instances separately. Classification accuracy measures agreement with reference labels; it does not establish tour validity or minimum tour cost.

- [x] **[Required]** Plot all five optimizers together for accuracy versus epochs and loss versus epochs, with labeled axes and legends (`results/figures/accuracy_vs_epochs.png`, `results/figures/loss_vs_epochs.png`; mean ± std bands across 3 seeds).
- [x] **[Required]** Include accuracy tables and substantive convergence analysis (README [Results](#6-results); `docs/member3_optimizers.md` §3.5–3.7).
- [x] **[Recommended]** Preserve raw logs behind every table and figure (per-run `metrics.csv`, `routing.json`, `config.json`, plus `all_runs.csv` and `manifest.json` under `results/` and `results/tuned/`).
- [x] **[Recommended]** Include timing comparisons and uncertainty summaries across repeated runs (`epoch_time.png`, mean ± std in `summary.csv`; timing caveats in `docs/member3_optimizers.md` §3.5/§3.7).
- [x] **[Recommended]** Compare against a simple routing baseline such as nearest neighbor (`mean_nn_cost` in `routing_summary.csv`; `figures/route_cost.png`).
- [x] **[Recommended]** Validate small instances against an exact method within feasible limits (Held-Karp in `src/routing/exact.py` (checked against brute force in `tests/test_exact.py`); all 75 test instances of 20 cities solved by `experiments/validate_exact.py` → `results/tuned/exact/`, `results/exact/`).
- [x] **[Recommended]** Explain failures, unstable runs, label limitations, and cases where classification accuracy and route quality disagree (Momentum overfitting, still-improving Adam/RMSprop, heuristic labels and accuracy-vs-tour-cost gap in `docs/member3_optimizers.md` §3.5–3.8).

## Mathematics and complexity checklist

- [x] **[Required]** Define layer equations, dimensions, weights, biases, activations, and output interpretation (`docs/member2_mlp_architecture.md` §2.1–2.2).
- [x] **[Required]** Define the loss mathematically and justify its fit to the target (definition in `docs/member2_mlp_architecture.md` §2.2; justification in README [§3](#3-model-architecture-and-system-pipeline)).
- [x] **[Required]** Explain backpropagation and how gradients reach trainable parameters (`docs/member2_mlp_architecture.md` §2.3; verified by finite differences in `tests/test_mlp.py`).
- [x] **[Required]** Present and explain update equations for all five optimizers (`docs/member3_optimizers.md` §3.1–3.2; awaiting teammate review).
- [x] **[Required]** Derive forward and backward time complexity and per-parameter optimizer update complexity (`docs/member2_mlp_architecture.md` §2.6; `docs/member3_optimizers.md` §3.3; awaiting teammate review).
- [x] **[Recommended]** Include model, activation, gradient, and optimizer-state memory costs to support the rubric's time/space analysis (space column in `docs/member2_mlp_architecture.md` §2.6; optimizer state in `docs/member3_optimizers.md` §3.3).
- [x] **[Recommended]** Analyze feature/label generation, route decoding, and reference-solver costs separately from MLP training (complexity and measured per-instance times in `docs/member3_optimizers.md` §3.8 and README [§8](#8-complexity); `results/tuned/exact/timing.json`).
- [x] **[Recommended]** Connect theoretical costs with measured timing without treating Big-O as an exact runtime prediction (`docs/member3_optimizers.md` §3.3, §3.5, §3.7).

**Suggested notation for the final derivation:** let `B` be batch size, `E` epochs, `N` training records, `d_l` layer widths, `W = Σ(d_(l-1) × d_l)` dense weights, and `P` all trainable parameters including biases. A dense MLP forward/backward pass typically costs `O(BW)` each; the listed optimizers take `O(1)` work per parameter, or `O(P)` per update. Express epoch/training cost using the actual number of batches. Explain additional state arrays rather than suggesting that all `O(P)` optimizers have identical memory or timing. Validate these assumptions against the final implementation.

## Report and submission checklist

### Suggested academic report order

- [ ] **[Recommended]** Title page: project, module, team names/IDs, and submission details.
- [ ] **[Recommended]** Abstract: problem, approach, experiment design, measured findings, and main limitation.
- [ ] **[Required]** Problem formulation: inputs, outputs, constraints, and objective.
- [ ] **[Required]** Algorithm justification: why the chosen MLP formulation and methods fit the task.
- [ ] **[Required]** System formulation: dataset preprocessing, feature design, network mathematics, and loss.
- [ ] **[Required]** Optimizer comparative evaluation: methodology, charts, tables, and convergence discussion.
- [ ] **[Required]** Algorithmic complexity: forward pass, backpropagation, and all optimizer updates.
- [ ] **[Recommended]** Critical discussion: trade-offs, generalization, routing quality, limitations, and threats to validity.
- [ ] **[Recommended]** Conclusion tied to measured evidence and justified future work.
- [ ] **[Required]** Consistent references and attribution for external text, code, data, and diagrams.
- [ ] **[Required]** Appendix with all implemented source code inline; a repository link alone is insufficient.
- [ ] **[Required]** Screenshot appendix showing correctness and runtime/environment evidence; resolve the brief's sorting/input-size wording with the lecturer.
- [ ] **[Required]** AI-use appendix containing every relevant prompt and its full received output when AI tools are used.
- [ ] **[Recommended]** Contribution table with responsibilities and supporting evidence.

### Evidence and academic integrity

- [ ] **[Required]** Ensure core work is demonstrably the team's own and external material is acknowledged.
- [ ] **[Required]** Keep complete AI prompts and outputs, including AI-generated explanations used in the project; summaries alone do not satisfy the stated log requirement.
- [ ] **[Recommended]** Preserve this planning conversation and the earlier conversation used to create the concept image for the AI-use record.
- [ ] **[Recommended]** Annotate AI-assisted work with verification performed and corrections made by the team.
- [ ] **[Recommended]** Capture readable screenshots with input, command, output, elapsed time, and matching run identifiers.
- [ ] **[Recommended]** Check that report numbers match exported logs and that all five optimizers appear throughout.

### Final submission gate

- [ ] **[Required]** Recheck the latest lecturer instructions, deadline, and required submission formats.
- [x] **[Recommended]** Run from a clean environment using the documented commands (fresh copy and new virtual environment with the pinned `requirements.txt`; all commands rerun and results reproduced exactly; see [Reproducibility](#reproducibility)).
- [x] **[Recommended]** Verify data availability or deterministic generation instructions (raw CSV committed in `data/raw/`; `python src/data/data_pipeline.py` regenerates identical splits (seed 42)).
- [ ] **[Recommended]** Inspect the final PDF for clipped figures, unreadable source code, missing captions, and broken references.
- [ ] **[Recommended]** Confirm every checked item has reviewable evidence and no placeholders remain in the final report.
- [ ] **[Required]** Submit source code and PDF through the specified DLE process before the confirmed deadline.
- [ ] **[Recommended]** Retain the submitted version and submission receipt.

## Reproducibility

**Environment validated:** Member 1 and Member 2's data preparation, MLP unit tests and tour decoding on Windows with Python 3.14.8, `numpy==2.5.3`, `pandas==3.0.6`, `matplotlib==3.11.2` (`requirements.txt`). Member 3's benchmarks, charts and the 37-test suite on Linux (Intel Core i3-1115G4, 4 threads, 15 GB RAM) with Python 3.14.8, `numpy 2.3.5`, `pandas 2.3.3`, `matplotlib 3.10.7`; the committed results come from this environment. **Clean-environment reproduction:** every documented command in [How to run](#10-how-to-run) was rerun on a fresh copy of the repository, in a new virtual environment with the pinned `requirements.txt` (`numpy 2.5.3`, `pandas 3.0.6`, `matplotlib 3.11.2`). All 37 tests passed, and every accuracy, loss, tour cost, gap, selected learning rate and exact optimum matched the committed results to the last reported digit. Only the epoch times differ: about 0.06–0.09 s per epoch with numpy 2.5.3 against 0.21–0.23 s with numpy 2.3.5. Absolute timings therefore depend on the numpy/BLAS build and should only be compared within one environment. A rerun on Windows by another team member is still outstanding. Commands are listed in [How to run](#10-how-to-run) and results in [Results](#6-results).

- [x] Record the tested Python version, operating system, hardware, and dependency versions (Python 3.14.8 on Windows, pinned in `requirements.txt`; Linux benchmark hardware and versions above and in every `config.json`).
- [x] Add exact installation and data-preparation commands after validating them (verified `data_pipeline.py` and `unittest`).
- [x] Add commands to train each optimizer and reproduce the complete comparison (`experiments/run_optimizers.py`, `experiments/tune_learning_rates.py`; [How to run](#10-how-to-run)).
- [x] Add commands to evaluate held-out instances, decode tours, and regenerate figures/tables (`run_optimizers.py` decodes the 75 test instances with `evaluate_routing`; `experiments/make_charts.py`).
- [x] Document seeds, saved configurations, checkpoint policy, and output locations (`docs/member3_optimizers.md` §3.4; [How to run](#10-how-to-run)).
- [ ] Have a different team member reproduce a representative run from the instructions.

## Milestones and completion rules

| Gate | Completion evidence | Lead |
| --- | --- | --- |
| 1. Scope agreed | Reviewed proposal/dataset; resolved lecturer questions; defined target and constraints | Bhagya + team |
| 2. Data ready | Reproducible features/labels, training-only preprocessing, leakage-safe splits | Bhagya |
| 3. MLP verified | Forward/loss/backward checks and a working small learning example | Zaid |
| 4. Optimizers integrated | Five verified update rules and controlled run configurations | Monishan |
| 5. Benchmarks complete | Raw logs, combined curves, route metrics, timing and repeat-run summaries | Sathish + team |
| 6. Analysis complete | Mathematical justification, complexity derivations and evidence-based discussion | All members |
| 7. Submission ready | Reproduction check, complete PDF appendices, AI log and final audit | Sathish + team |

**Definition of done:** check an item only when the relevant code, data, experiment artifact, report section, or written clarification exists and another team member has reviewed it. Add evidence paths or commit references beside completed items. Update this plan when the final proposal or lecturer guidance changes.
