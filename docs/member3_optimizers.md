## 3. Optimizers & Controlled Experiments (Member 3 - Monishan)

All five optimizers are written from scratch in NumPy (`src/optimizers/`). Each one is built from `model.parameters()`, which returns the `(param, grad)` array pairs of Zaid's MLP. Each optimizer keeps one state array per parameter where it needs state, and exposes `step()`. Every update is done **in place** (`param -= ...`, `v *= beta`, ...). Rebinding a name (`param = param - ...`) would create a new array that the model never sees. `tests/test_optimizers.py::TestInPlace` checks that the model and the optimizer still hold the same array objects after `step()`.

Notation: $w$ is a parameter array, $g = \nabla_w \mathcal{L}$ is its mini-batch gradient (already batch-averaged by the loss), $\eta$ is the learning rate, and all operations are element-wise.

---

### 3.1 Update rules

| Optimizer | Update equations | State per parameter | Hyperparameters (baseline) |
| --- | --- | --- | --- |
| **SGD** (`sgd.py`) | $w \leftarrow w - \eta g$ | none | $\eta = 0.05$ |
| **Momentum SGD** (`momentum.py`) | $v \leftarrow \beta v + g$ <br> $w \leftarrow w - \eta v$ | velocity $v$ (init 0) | $\eta = 0.05,\ \beta = 0.9$ |
| **AdaGrad** (`adagrad.py`) | $G \leftarrow G + g^2$ <br> $w \leftarrow w - \eta\, g / (\sqrt{G} + \epsilon)$ | squared-gradient sum $G$ (init 0) | $\eta = 0.05,\ \epsilon = 10^{-8}$ |
| **RMSprop** (`rmsprop.py`) | $s \leftarrow \rho s + (1-\rho) g^2$ <br> $w \leftarrow w - \eta\, g / (\sqrt{s} + \epsilon)$ | squared-gradient running average $s$ (init 0) | $\eta = 0.001,\ \rho = 0.9,\ \epsilon = 10^{-8}$ |
| **Adam** (`adam.py`) | $m \leftarrow \beta_1 m + (1-\beta_1) g$ <br> $v \leftarrow \beta_2 v + (1-\beta_2) g^2$ <br> $\hat m = m / (1-\beta_1^t),\ \hat v = v / (1-\beta_2^t)$ <br> $w \leftarrow w - \eta\, \hat m / (\sqrt{\hat v} + \epsilon)$ | first moment $m$, second moment $v$ (init 0), one shared step counter $t$ (starts at 1) | $\eta = 0.001,\ \beta_1 = 0.9,\ \beta_2 = 0.999,\ \epsilon = 10^{-8}$ |

**What each one does and why these settings were chosen**

* **SGD** steps straight down the current mini-batch gradient. Its noise and its sensitivity to badly scaled directions make it the reference point the other four are judged against. $\eta = 0.05$ is a conventional value for a ReLU MLP trained with plain gradient steps and batch-averaged cross-entropy.
* **Momentum** keeps an exponentially weighted sum of past gradients. This damps oscillation across steep directions and speeds movement along consistent ones. With this (un-damped) form, a constant gradient produces a velocity that tends to $g/(1-\beta) = 10g$. **At the same $\eta$, Momentum therefore takes steps up to 10× larger than SGD.** $\beta = 0.9$ is the standard choice.
* **AdaGrad** divides each weight's step by the root of its accumulated squared gradients. Rarely updated weights keep larger steps and frequently updated ones get smaller steps. Because $G$ only grows, the effective learning rate decays roughly like $1/\sqrt{t}$, so AdaGrad needs a fairly large initial $\eta$ (0.05 here) and can stall late in training.
* **RMSprop** fixes AdaGrad's ever-shrinking step by replacing the sum with a running average ($\rho = 0.9$ remembers roughly the last 10 steps). The step size is then about $\eta$ per weight whatever the gradient's scale, so the much smaller conventional $\eta = 0.001$ is used.
* **Adam** combines momentum ($m$) with RMSprop-style scaling ($v$). Since $m$ and $v$ start at zero they are biased towards zero early on. Dividing by $1-\beta^t$ removes that bias, which is why $t$ must start at 1: at $t = 0$ the correction would divide by zero. After bias correction the first step is exactly $\eta \cdot g/(|g|+\epsilon) \approx \eta \cdot \text{sign}(g)$ for every weight (checked in `TestAdamBiasCorrection`). $\eta = 0.001,\ \beta_1 = 0.9,\ \beta_2 = 0.999$ are the defaults recommended by Kingma & Ba (2015).
* $\epsilon = 10^{-8}$ only prevents division by zero. It is added **after** the square root, exactly as in the formulas above.

---

### 3.2 Hand-calculation check (two steps)

One weight $w_0 = 1.0$, constant gradient $g = 0.5$, $\eta = 0.1$ for every optimizer, other hyperparameters as above. `tests/test_optimizers.py::TestHandCalculation` repeats this calculation with plain Python floats and checks both the optimizer classes and the expected values below.

| Optimizer | Step 1 state | $w_1$ | Step 2 state | $w_2$ |
| --- | --- | --- | --- | --- |
| SGD | - | 1 − 0.1·0.5 = **0.95** | - | 0.95 − 0.05 = **0.90** |
| Momentum | $v = 0.5$ | 1 − 0.1·0.5 = **0.95** | $v = 0.9·0.5 + 0.5 = 0.95$ | 0.95 − 0.095 = **0.855** |
| AdaGrad | $G = 0.25,\ \sqrt G = 0.5$ | 1 − 0.1·0.5/0.5 = **0.90** | $G = 0.5,\ \sqrt G = 0.70711$ | 0.90 − 0.070711 = **0.829289** |
| RMSprop | $s = 0.1·0.25 = 0.025,\ \sqrt s = 0.158114$ | 1 − 0.316228 = **0.683772** | $s = 0.9·0.025 + 0.025 = 0.0475,\ \sqrt s = 0.217945$ | 0.683772 − 0.229416 = **0.454357** |
| Adam | $m = 0.05,\ v = 0.00025$ <br> $\hat m = 0.05/0.1 = 0.5,\ \hat v = 0.00025/0.001 = 0.25$ | 1 − 0.1·0.5/0.5 = **0.90** | $m = 0.095,\ v = 0.00049975$ <br> $\hat m = 0.095/0.19 = 0.5,\ \hat v = 0.00049975/0.001999 = 0.25$ | 0.90 − 0.1 = **0.80** |

(Adam's exact value is 0.800000004 and AdaGrad's step-1 value is 0.900000002; the tiny excess comes from $\epsilon$.)

Observations worth carrying into the analysis:
* With a constant gradient, bias-corrected Adam behaves like sign-SGD with step $\eta$. Its step size does not depend on the gradient's magnitude.
* RMSprop's first step is about $\eta/\sqrt{1-\rho} \approx 3.16\eta$, because $s$ starts at zero and is **not** bias-corrected. That is why RMSprop moves furthest here, and why it needs a small $\eta$.
* AdaGrad's step shrinks from 0.1 to 0.071 after just one step, which shows its decaying effective learning rate.

---

### 3.3 Time and memory complexity of one update

Let $P$ be the number of trainable parameters. For the model `60 → 128 → 64 → 20`, **$P = 17{,}364$** (17,152 weights + 212 biases).

Every optimizer touches each parameter a constant number of times, so **one `step()` is $O(P)$ for all five.** They differ only in the constant: how much element-wise work is done per weight, and how many extra arrays are stored.

| Optimizer | Element-wise work per weight per step (approx.) | Extra state memory | Floats (P = 17,364) | Bytes (float64) |
| --- | --- | --- | --- | --- |
| SGD | 2 (scale, subtract) | 0 | 0 | 0 |
| Momentum | 4 (decay, add, scale, subtract) | $1P$ ($v$) | 17,364 | 138,912 (≈ 136 KiB) |
| AdaGrad | 7 (square, add, sqrt, +ε, scale, divide, subtract) | $1P$ ($G$) | 17,364 | 138,912 (≈ 136 KiB) |
| RMSprop | 9 (decay, square, scale, add, sqrt, +ε, scale, divide, subtract) | $1P$ ($s$) | 17,364 | 138,912 (≈ 136 KiB) |
| Adam | ~14 (two moment updates, two bias corrections, sqrt, +ε, scale, divide, subtract) | $2P$ ($m$, $v$) + 1 integer $t$ | 34,728 | 277,824 (≈ 271 KiB) |

The `optimizer_state_floats` field in every `results/<run>/config.json` records the exact state size, measured with `Optimizer.state_size()`. The NumPy expressions also allocate short-lived temporary arrays (for example $\hat m$, $\hat v$ and $\sqrt{s}$) of size $\le P$. These are freed after each step and are not counted as persistent state.

**Cost per epoch and full training run.** With $N = 6{,}650$ training samples and batch size $B = 64$, one epoch performs $\lceil N/B \rceil = 104$ optimizer steps, so the update cost is $O(\lceil N/B\rceil P)$ per epoch. Forward and backward passes cost $O(BW)$ per batch, i.e. $O(NW)$ per epoch, where $W = 17{,}152$ (see `docs/member2_mlp_architecture.md`). Each batch therefore does about $B = 64$ times more forward/backward work than optimizer work. For $E$ epochs:

$$T_{\text{train}} = O\big(E \cdot N \cdot W + E \lceil N/B\rceil \cdot c_{\text{opt}} P\big), \qquad M_{\text{opt}} = k_{\text{opt}} P$$

where $c_{\text{opt}}$ is the per-weight constant above and $k_{\text{opt}} \in \{0, 1, 1, 1, 2\}$. Because the optimizer term is so much smaller than the forward/backward term, **all five optimizers should have similar epoch times.** Adam is expected to be slightly slower and SGD slightly faster. §3.5 and §3.7 compare this prediction with the measured times. Big-O describes how cost grows; it does not predict exact runtime.

---

### 3.4 Controlled-experiment methodology

**Runner:** `experiments/run_optimizers.py`; training loop: `src/training/trainer.py`.

**Held identical across all five optimizers (within a seed)**

| Factor | How it is enforced |
| --- | --- |
| Initial weights | For each seed, one `MLP(seed=seed)` is created and `w0 = model.get_weights()` is saved. Before every optimizer run the runner calls `model.set_weights(w0)`. |
| Optimizer state | A **new** optimizer object is created for every run, so velocity, accumulators, moments and Adam's $t$ all start at zero. |
| Batch order | `train()` creates `np.random.default_rng(seed)` itself and uses it only to shuffle the indices at the start of each epoch. Every optimizer with the same seed therefore receives exactly the same mini-batches in the same order. `tests/test_trainer.py::test_every_optimizer_sees_the_same_batches` spies on the model's inputs to confirm this. |
| Epochs, batch size | Same values for all five (defaults: 50 epochs, batch 64; the last batch of each epoch holds 58 samples, none are dropped). |
| Data, features, split | Bhagya's `processed.npz`: the same 6,650 / 1,425 / 1,425 samples, with the split done at instance level. |
| Architecture, loss, init | `60 → 128 → 64 → 20` ReLU, He/Xavier init, softmax cross-entropy (Zaid's model, unchanged). |
| Environment | All runs execute sequentially in one process, on one machine, with the same library versions (recorded in each `config.json`). The **execution order of the five optimizers is shuffled per seed** (`optimizer_run_order`, its own seeded generator; recorded as `run_order` in `manifest.json`), so slow drift in machine speed is spread across optimizers instead of always penalising the one that runs last. The shuffle has no effect on weights or batches. |

**Seeds.** Seeds 42, 43 and 44 each set **both** the initial weights $w_0$ and the batch order. Within a seed the five optimizers form a matched (paired) comparison. Across seeds, the mean ± sample standard deviation (ddof = 1) shows how sensitive each optimizer is to initialisation and data order. Three seeds give only a rough estimate of variability.

**Learning-rate policy.** Each optimizer runs at a conventional baseline learning rate for its family: 0.05 for SGD, Momentum and AdaGrad; 0.001 for RMSprop and Adam. The baseline run does no tuning, and every value is published in `config.json`, `summary.csv` and the result tables. Any of them can be overridden, e.g. `--lr-adam 0.002`. A separate **tuned** run (§3.6–3.7) gives every optimizer the same tuning budget.

**Why identical learning rates would not be fair.** The same $\eta$ means a different step size for each method:
* Momentum's effective step is up to $\eta/(1-\beta) = 10\eta$.
* Adam and RMSprop normalise each gradient, so their step is about $\eta$ per weight whatever the gradient's scale. SGD's step is $\eta|g|$, which is tiny when gradients are small.
* AdaGrad's effective step keeps shrinking as $1/\sqrt t$.

Setting $\eta = 0.05$ for Adam would make its steps far too large, and $\eta = 0.001$ for SGD would make it barely move. Either choice would decide the outcome before the experiment starts. Using each family's recommended default is a more neutral baseline, though not a perfect one. A fairer comparison gives every optimizer the same tuning budget, with selection made on validation data only. That is the tuned run in §3.6–3.7.

**Timing rule.** `epoch_time_s` is measured with `time.perf_counter()` around the **training loop only**: the epoch's shuffle, then forward, loss, backward and `optimizer.step()` for every mini-batch. Validation, checkpoint copying, test evaluation, route decoding, file writing and plotting all happen outside the timer. Times are wall-clock on a single machine and include NumPy/BLAS threading effects, so small differences between optimizers are within measurement noise.

**Checkpoint rule.** After each epoch the model is evaluated on the validation split. The weights from the epoch with the **highest validation accuracy** are kept. On ties the **earliest** such epoch wins, because the comparison is a strict `>`. When training ends, those weights are restored into the model and saved as `best_weights.npz`.

**Test-set rule.** `train()` has no test-data parameter, so test data cannot influence training or checkpoint selection. The runner evaluates the test split **once per run**, on the restored best checkpoint. It then decodes all 75 test instances with Zaid's `evaluate_routing` (masked greedy decoding, `validate_tour`, closed-tour cost). It compares the result with Nearest Neighbour and with the NN + 2-opt reference tours, where gap = $100 \cdot (C_{\text{model}} - C_{\text{ref}})/C_{\text{ref}}$ averaged over instances.

**Outputs per run** (`results/<optimizer>_seed<n>/`):
* `config.json`: all hyperparameters, seed, epochs, batch size, model size, rules, Python/NumPy versions, platform and UTC timestamp.
* `metrics.csv`: `epoch, train_loss, val_loss, val_acc, epoch_time_s`, where `train_loss` is the mean of that epoch's batch losses.
* `best_weights.npz`: the best-validation checkpoint (git-ignored).
* `routing.json`: route metrics plus per-instance model, NN and reference costs.

**Aggregates** (`results/` for the baseline, `results/tuned/` for the tuned run): `all_runs.csv` (one row per run), `summary.csv` and `routing_summary.csv` (mean/std across seeds), `manifest.json` (label, exact command, run list and per-seed run order), `figures/*.png` and `tables/*.{csv,md}` (from `experiments/make_charts.py`). Every `config.json` and `manifest.json` carries an `experiment`/`label` field (`baseline` or `tuned`), and every chart footer starts with `[BASELINE]` or `[TUNED]`.

---

### 3.5 Measured results (baseline run)

Command: `python experiments/run_optimizers.py` (50 epochs, batch 64, seeds 42/43/44, optimizer order shuffled per seed; Python 3.14.8, NumPy 2.3.5, Linux; 175.5 s wall time). Values are mean ± sample std across the three seeds. Source files: `results/summary.csv`, `results/routing_summary.csv`, `results/tables/*.md`, `results/figures/*.png`.

| Optimizer | LR | Test acc (%) | Best val acc (%) | Best epoch | Mean epoch time (s) | Valid tours (%) | Mean tour cost | Gap vs ref (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SGD | 0.05 | 69.01 ± 1.13 | 68.91 ± 0.25 | 46.3 ± 4.0 | 0.2116 ± 0.0223 | 100.0 | 490.71 ± 1.29 | 24.97 ± 0.32 |
| SGD + Momentum | 0.05 | 60.23 ± 1.18 | 61.54 ± 0.78 | 25.0 ± 6.1 | 0.2181 ± 0.0067 | 100.0 | 529.56 ± 3.04 | 34.94 ± 0.71 |
| AdaGrad | 0.05 | 67.51 ± 0.19 | 67.72 ± 0.49 | 29.7 ± 16.3 | 0.2338 ± 0.0143 | 100.0 | 495.85 ± 9.20 | 26.26 ± 2.30 |
| RMSprop | 0.001 | 69.31 ± 0.11 | 70.74 ± 0.25 | 29.3 ± 3.1 | 0.2287 ± 0.0097 | 100.0 | 483.22 ± 2.77 | 23.09 ± 0.72 |
| Adam | 0.001 | 70.69 ± 0.73 | 71.16 ± 0.35 | 35.3 ± 6.5 | 0.2154 ± 0.0082 | 100.0 | 479.55 ± 4.91 | 22.06 ± 1.27 |

Test-instance baselines (75 × 20 cities): Nearest Neighbour mean cost **451.32**; reference NN + 2-opt mean cost **393.09**.

What the logs show:
* **Adam and RMSprop** have the highest validation and test accuracy, and the lowest validation loss (≈ 0.81–0.85), which stays flat after epoch ~20. This fits the per-weight normalisation described in §3.1.
* **SGD** converges slowest, reaching ~65% only around epoch 20. Its best epoch is 46.3 on average, so it was **still improving at epoch 50**, and its final ranking depends on the 50-epoch budget.
* **Momentum at η = 0.05 overfits.** Its training loss drops lowest of all (≈ 0.26 at epoch 50), while validation loss rises from ≈ 1.3 at epoch 10 to ≈ 2.4 at epoch 50 and validation accuracy plateaus at ~58–60%. This is the "effective step ≈ 10η" effect from §3.4. It is a learning-rate interaction, not evidence that momentum is a worse method.
* **AdaGrad** learns fastest in the first ~8 epochs, then levels off at ~66–67% as its effective learning rate shrinks. Validation loss creeps up slightly after epoch ~20.
* **Epoch time** (with the optimizer order shuffled per seed). All five sit between 0.21 and 0.23 s, and the stds (0.007–0.022 s) overlap. The baseline run therefore **cannot rank the optimizers by speed**. Per-seed means show why: seed 43 was slower for every optimizer (e.g. SGD 0.206 / 0.236 / 0.193 s for seeds 42 / 43 / 44), so machine-speed drift during this run is larger than the differences between optimizers. Shuffling the order spreads this drift across optimizers but cannot remove it. The tuned run (§3.7) shows the same pattern, so timings are only compared **within** a run, never across runs.
* **Accuracy and loss are fully reproducible.** Rerunning the baseline with a different optimizer order gave identical accuracy, loss and tour cost to the earlier run, so the order shuffle only affects timing.
* **Accuracy vs route quality.** Every decoded tour is valid (100%) thanks to masking. However, even the best model (Adam, ≈ 71% next-city accuracy) produces tours ≈ 22% longer than the reference and ≈ 6% longer than plain Nearest Neighbour. One wrong step sends the rest of the greedy tour along a different path, so ~70% per-step accuracy does not give near-reference tours. Across optimizers, the ranking by accuracy and the ranking by tour cost largely agree (Adam best, Momentum worst).

---

### 3.6 Equal-budget learning-rate tuning

Command: `python experiments/tune_learning_rates.py` (tuning: 253.4 s; tuned benchmark: 180.6 s). Source files: `results/tuned/tuning/tuning_results.csv`, `selected_lrs.json`, `tuning_table.md`.

**Protocol**
* **Equal budget.** Every optimizer tries **5 learning rates**, the same relative grid around its baseline rate: ×0.03, ×0.1, ×0.3, ×1 and ×3. The baseline is part of the grid, so tuning can never pick something that is worse on validation than the baseline.
* **Validation only.** Each try trains for 50 epochs (batch 64) from the same initial weights, with a fresh optimizer and the same batch order. Selection uses the best validation accuracy, and ties go to the smaller learning rate. Test data is never loaded during tuning.
* **Separate tuning seed.** Tuning uses seed **0**, which is not one of the final seeds. The selected rates are then rerun from scratch with seeds 42/43/44, so the reported numbers do not reuse the run that chose the rate.

**Tuning grid (best validation accuracy, seed 0)**

| Optimizer      |          x0.03 |           x0.1 |           x0.3 |            x1 |            x3 | Selected LR |
| -------------- | -------------: | -------------: | -------------: | ------------: | ------------: | ----------: |
| SGD            | 0.0015: 17.75% |  0.005: 36.77% |  0.015: 68.77% |  0.05: 69.47% |  0.15: 64.70% |        0.05 |
| SGD + Momentum | 0.0015: 68.35% |  0.005: 71.16% |  0.015: 66.04% |  0.05: 59.93% |  0.15: 63.23% |       0.005 |
| AdaGrad        | 0.0015: 35.51% |  0.005: 63.37% |  0.015: 73.26% |  0.05: 69.12% |  0.15: 65.33% |       0.015 |
| RMSprop        |  3e-05: 27.86% | 0.0001: 53.47% | 0.0003: 71.16% | 0.001: 70.53% | 0.003: 65.54% |      0.0003 |
| Adam           |  3e-05: 30.11% | 0.0001: 57.33% | 0.0003: 71.58% | 0.001: 71.16% | 0.003: 67.93% |      0.0003 |

All five selected rates lie **inside** the grid, with a worse value on both sides, so every optimum is bracketed. An earlier 4-point grid (×0.1 … ×3) had put Momentum at its smallest value, 0.005. Adding ×0.03 confirmed that 0.005 is a real peak: 0.0015 → 68.35%, 0.005 → 71.16%, 0.015 → 66.04%.

**Momentum and SGD pick the same effective step.** Momentum's selected rate, 0.005, gives an effective step of $\eta/(1-\beta) = 0.005/0.1 = 0.05$. That is exactly SGD's selected rate. This matches the analysis in §3.1/§3.4: once its built-up velocity is accounted for, Momentum wants the same step size as plain SGD. The baseline's $\eta = 0.05$ gave Momentum an effective step of 0.5, which explains its overfitting in §3.5.

Note that the tuning-seed accuracies are slightly optimistic, because they are the maximum of five tries. AdaGrad's 73.26% on seed 0 became 72.12 ± 0.53% on seeds 42–44. This is why the selected rates are re-evaluated on fresh seeds.

---

### 3.7 Baseline vs tuned

**Tuned benchmark** (`results/tuned/summary.csv`, `results/tuned/routing_summary.csv`; 50 epochs, batch 64, seeds 42/43/44):

| Optimizer      |     LR | Test acc (%) | Best val acc (%) |  Best epoch | Final train loss |  Epoch time (s) | Valid tours (%) | Mean tour cost | Gap vs ref (%) |
| -------------- | -----: | -----------: | ---------------: | ----------: | ---------------: | --------------: | --------------: | -------------: | -------------: |
| SGD            |   0.05 | 69.01 ± 1.13 |     68.91 ± 0.25 |  46.3 ± 4.0 |    0.618 ± 0.013 | 0.2208 ± 0.0135 |           100.0 |  490.71 ± 1.29 |   24.97 ± 0.32 |
| SGD + Momentum |  0.005 | 70.95 ± 0.07 |     70.46 ± 0.60 | 31.3 ± 10.0 |    0.591 ± 0.010 | 0.2195 ± 0.0013 |           100.0 |  481.40 ± 2.85 |   22.62 ± 0.83 |
| AdaGrad        |  0.015 | 72.87 ± 0.47 |     72.12 ± 0.53 |  42.7 ± 6.1 |    0.598 ± 0.007 | 0.2332 ± 0.0163 |           100.0 |  474.87 ± 7.96 |   20.94 ± 1.98 |
| RMSprop        | 0.0003 | 71.04 ± 0.32 |     71.30 ± 0.83 |  48.0 ± 2.6 |    0.723 ± 0.011 | 0.2333 ± 0.0009 |           100.0 |  484.87 ± 3.35 |   23.42 ± 0.93 |
| Adam           | 0.0003 | 72.40 ± 0.80 |     71.88 ± 0.64 |  49.3 ± 1.2 |    0.669 ± 0.008 | 0.2335 ± 0.0159 |           100.0 |  479.87 ± 4.20 |   22.22 ± 1.11 |

**Baseline vs tuned** (`results/tuned/tables/baseline_vs_tuned.md`; test split, mean ± std across seeds):

| Optimizer      | Baseline LR | Tuned LR | Baseline test acc (%) | Tuned test acc (%) | Baseline tour cost | Tuned tour cost | Baseline gap (%) | Tuned gap (%) |
| -------------- | ----------: | -------: | --------------------: | -----------------: | -----------------: | --------------: | ---------------: | ------------: |
| SGD            |        0.05 |     0.05 |          69.01 ± 1.13 |       69.01 ± 1.13 |      490.71 ± 1.29 |   490.71 ± 1.29 |     24.97 ± 0.32 |  24.97 ± 0.32 |
| SGD + Momentum |        0.05 |    0.005 |          60.23 ± 1.18 |       70.95 ± 0.07 |      529.56 ± 3.04 |   481.40 ± 2.85 |     34.94 ± 0.71 |  22.62 ± 0.83 |
| AdaGrad        |        0.05 |    0.015 |          67.51 ± 0.19 |       72.87 ± 0.47 |      495.85 ± 9.20 |   474.87 ± 7.96 |     26.26 ± 2.30 |  20.94 ± 1.98 |
| RMSprop        |       0.001 |   0.0003 |          69.31 ± 0.11 |       71.04 ± 0.32 |      483.22 ± 2.77 |   484.87 ± 3.35 |     23.09 ± 0.72 |  23.42 ± 0.93 |
| Adam           |       0.001 |   0.0003 |          70.69 ± 0.73 |       72.40 ± 0.80 |      479.55 ± 4.91 |   479.87 ± 4.20 |     22.06 ± 1.27 |  22.22 ± 1.11 |

What changes after equal-budget tuning:
* **Momentum gains the most:** +10.7 points of test accuracy (60.23% → 70.95%), and its tour cost drops from 529.56 to 481.40. With a step matched to SGD's, Momentum now beats SGD by about 2 points (70.95% vs 69.01%), with the smallest seed-to-seed spread of all (± 0.07). Its baseline last place was caused entirely by the learning rate.
* **AdaGrad gains +5.4 points** (67.51% → 72.87%) at lr 0.015. It is now joint top with Adam (72.40 ± 0.80%); the 0.5-point gap is within one standard deviation, so neither can be called better. AdaGrad also produces the cheapest tours (474.87, +20.94% vs reference), but its tour-cost std (± 7.96) is the largest.
* **Adam and RMSprop gain +1.7 points** at lr 0.0003 (Adam 70.69% → 72.40%, RMSprop 69.31% → 71.04%), but their tour cost does not improve (479.55 → 479.87 and 483.22 → 484.87). **Both are still improving at epoch 50:** their best epochs average 49.3 ± 1.2 and 48.0 ± 2.6, and Adam's mean validation accuracy is still rising (67.4% → 69.9% → 71.5% at epochs 30/40/50). With 50 epochs the smaller learning rate is under-trained. A longer budget would probably favour them further, and the 50-epoch limit is part of what these numbers measure.
* **SGD is unchanged**, because its baseline rate (0.05) was already its best grid value. Its numbers are identical in both tables, which confirms that runs are reproducible across separate executions.
* **The spread between optimizers shrinks** from 10.5 points (60.23–70.69%) to 3.9 points (69.01–72.87%). Under equal tuning effort, the choice of optimizer matters much less than the choice of learning rate.
* **Tour quality barely separates the tuned optimizers.** Mean tour costs range only from 474.87 to 490.71 (gap +20.9% to +25.0%), and **every one is still worse than plain Nearest Neighbour (451.32)**. About 71–73% per-step accuracy is not enough for greedy decoding to beat the heuristic it imitates.
* **Timing.** The tuned run's epoch times (0.220–0.234 s) again overlap within their stds (up to ± 0.016 s). Per-seed values show the same machine drift as the baseline (e.g. Adam 0.218 / 0.233 / 0.250 s for seeds 42 / 43 / 44). The ordering SGD ≈ Momentum < AdaGrad ≈ RMSprop ≈ Adam is consistent with the per-weight work in §3.3, but these measurements cannot confirm it.

---

### 3.8 Exact optimality check and cost of the non-training stages

Command: `python experiments/validate_exact.py` (tuned checkpoints → `results/tuned/exact/`) and `python experiments/validate_exact.py --results-dir results` (baseline checkpoints → `results/exact/`).

All 75 held-out 20-city test instances were solved **exactly** with Held-Karp dynamic programming (`src/routing/exact.py`, checked against brute force in `tests/test_exact.py`). This gives the true optimality gap of every tour source:

| Tours | Mean tour cost | Mean gap vs optimum (%) | Optimal tours (%) |
| --- | ---: | ---: | ---: |
| Exact optimum (Held-Karp) | 385.01 | 0.00 | 100.0 |
| Nearest Neighbour | 451.32 | 17.15 | 0.0 |
| NN + 2-opt reference labels | 393.09 | 2.08 | 42.7 |
| MLP + SGD (tuned) | 490.71 ± 1.29 | 27.44 ± 0.31 | 0.0 |
| MLP + SGD + Momentum (tuned) | 481.40 ± 2.85 | 25.04 ± 0.81 | 0.0 |
| MLP + AdaGrad (tuned) | 474.87 ± 7.96 | 23.32 ± 2.05 | 0.0 |
| MLP + RMSprop (tuned) | 484.87 ± 3.35 | 25.87 ± 0.93 | 0.0 |
| MLP + Adam (tuned) | 479.87 ± 4.20 | 24.62 ± 1.11 | 0.0 |

* **The labels are good:** the NN + 2-opt reference tours are only 2.08% above optimal on average, and exactly optimal on 32 of the 75 instances. The model's weak tours are not caused by poor labels.
* **The model's tours are 23–27% above optimal**, worse than Nearest Neighbour (17.15%), and none of the 1,125 decoded tours (15 models × 75 instances) is optimal. Their mean costs exactly match the route evaluation in §3.7, which confirms both pipelines agree.
* Baseline checkpoints (`results/exact/`) range from 24.50% (Adam) to 37.64% (Momentum at η = 0.05) above optimal.

**Cost of the non-training stages.** Costs are per 20-city instance, with $n$ the number of cities. Measured times are means over the 75 instances, from `results/tuned/exact/timing.json`.

| Stage | Time complexity | Space | Measured (ms) |
| --- | --- | --- | ---: |
| Feature building (`tour_to_samples`) | $O(n^2)$: $n-1$ steps × $3n$ features | $O(n^2)$ | 0.12 |
| Nearest Neighbour | $O(n^2)$ | $O(n)$ | 0.05 |
| 2-opt (one improvement pass) | $O(n^2)$ per pass; number of passes is input-dependent | $O(n)$ | 0.38 |
| Model decoding (`decode_tour`) | $O(nW + n^2)$ | $O(\sum_l d_l + P + n^2)$ | 0.70 |
| Exact Held-Karp | $O(n^2 2^n)$ | $O(n 2^n)$ | 971 |
| Whole data pipeline (500 instances of 20 cities + the 100-city baseline) | $O(I \cdot n^2 \cdot \text{passes})$ | $O(I n^2)$ | ≈ 1.5 s in total (`python src/data/data_pipeline.py`) |

These stages are all small compared with training. One training epoch takes ≈ 220 ms, while generating features, labels and NN tours costs well under 1 ms per instance. Model decoding costs about twice as much as 2-opt because it runs 19 forward passes, but it is still under a millisecond. The exponential Held-Karp is over 1,000× slower than any other stage, even at $n = 20$ (≈ 1,400× model decoding, ≈ 2,500× 2-opt). At $n = 100$ it would need $2^{99}$ subsets, which is why the exact method is only used to *validate* small instances and heuristics generate the labels.

---

### 3.9 Limitations

* **Fixed instance size.** The MLP is trained on 20-city instances with 60 inputs and 20 outputs, so it **cannot directly decode the full 100-city instance**. `decode_tour` raises an error when `input_dim != 3n`. The 100-city matrix is only used as the source of the sub-problems and for the NN / 2-opt baseline (991.46 → 831.64).
* **Heuristic labels.** Labels come from Nearest Neighbour + 2-opt tours, not optimal tours. They are within 2.08% of optimal on average (§3.8), but accuracy still measures agreement with a heuristic, not optimality.
* **Shared geography.** Every instance is sampled from the same 100 cities. Splitting at instance level prevents whole tours leaking between splits, but test instances still reuse cities and edges seen in training, so this is not a test of generalisation to new maps.
* **Limited tuning.** The baseline uses one learning rate per optimizer. The tuned run searches only 5 learning rates with one tuning seed, and leaves all other hyperparameters (β, ρ, ε, batch size, epochs) fixed. A wider or multi-seed search could change the ranking.
* **Few seeds.** Three seeds give only rough mean ± std estimates. No significance test is claimed.
* **Timing noise.** Epoch times come from one laptop CPU (Intel Core i3-1115G4, 4 threads) and include Python and BLAS overhead. In both runs, drift in machine speed (up to ≈ 23% between seeds for the same optimizer: SGD 0.193 vs 0.236 s in the baseline) was larger than the differences between optimizers, so the measurements cannot rank the optimizers by speed. A dedicated timing benchmark (pinned CPU frequency, repeated interleaved runs) would be needed for that. Absolute times also depend on the numpy/BLAS build: a clean rerun with the pinned numpy 2.5.3 reproduced every accuracy and cost exactly, but its epochs took ≈ 0.06–0.09 s instead of ≈ 0.21–0.23 s.
* **Greedy decoding.** Tours are built by masked argmax with no beam search or 2-opt post-processing. Classification errors early in a tour can push the rest of the tour off course, so route cost can be much worse than accuracy suggests.
