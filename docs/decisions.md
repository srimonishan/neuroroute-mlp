# Decision log

Shared record of project decisions and changed assumptions. Every entry names where the decision is implemented, so it can be checked against the code. Add new decisions at the bottom.

| # | Date | Area | Decision | Reason | Evidence |
| ---: | --- | --- | --- | --- | --- |
| 1 | 2026-11-25 | Data (Member 1) | Generate 500 synthetic sub-problems of 20 cities from the single supplied 100-city instance | One instance yields only 99 decision steps, too few to train and evaluate an MLP; the brief allows synthetic data generation | `src/data/data_pipeline.py`, `data/README.md` §1.3 |
| 2 | 2026-11-25 | Data (Member 1) | Label each instance with a Nearest Neighbour + 2-opt tour, rotated to start at city 0, in one canonical direction | Exact solving of every training instance was not planned; canonical tours stop equivalent tours giving conflicting labels | `make_instances`, `data/README.md` §1.3 |
| 3 | 2026-11-25 | Data (Member 1) | 60 features = one-hot current city + visited mask + distances scaled by the instance maximum | Fixed-size input for a fixed 20-class output | `tour_to_samples`, `data/README.md` §1.3 |
| 4 | 2026-11-25 | Data (Member 1) | Split 70/15/15 **by instance** before decomposing tours into steps (seed 42) | Prevents steps of the same tour from appearing in different splits | `build_dataset`, `data/README.md` §1.4 |
| 5 | 2026-11-29 | Model (Member 2) | MLP 60 → 128 → 64 → 20, ReLU, He/Xavier initialisation, softmax cross-entropy, masked greedy decoding | Multi-class next-city classification; masking guarantees valid tours | `src/models/`, `src/routing/decoder.py`, `docs/member2_mlp_architecture.md` |
| 6 | 2026-11-29 | Optimizers (Member 3) | All five optimizers written from scratch in NumPy with in-place updates; $\epsilon = 10^{-8}$ for AdaGrad, RMSprop and Adam | The brief requires the core algorithm to be the group's own work; in-place updates keep the model's arrays shared | `src/optimizers/`, `tests/test_optimizers.py` |
| 7 | 2026-11-29 | Experiments (Member 3) | Each seed (42, 43, 44) sets its own initial weights **and** batch order; all five optimizers share them within a seed | Paired comparison within a seed; the std across seeds also captures sensitivity to initialisation | `experiments/run_optimizers.py`, `docs/member3_optimizers.md` §3.4 |
| 8 | 2026-11-29 | Experiments (Member 3) | Checkpoint = best validation accuracy, earliest epoch on ties; test split evaluated once per run on that checkpoint | Model selection must never use test data | `src/training/trainer.py`, `tests/test_trainer.py` |
| 9 | 2026-11-29 | Experiments (Member 3) | Epoch time = `perf_counter` around shuffle + forward + backward + step only | Evaluation cost must not be charged to the optimizer | `src/training/trainer.py` |
| 10 | 2026-11-29 | Experiments (Member 3) | Baseline learning rates: 0.05 (SGD, Momentum, AdaGrad), 0.001 (RMSprop, Adam) | Conventional defaults per family; identical rates would not be fair (e.g. Momentum's effective step is 10η) | `docs/member3_optimizers.md` §3.4 |
| 11 | 2026-11-29 | Experiments (Member 3) | Add an equal-budget tuning run: 5 learning rates per optimizer (×0.03 … ×3 of baseline), validation only, tuning seed 0, results kept separate in `results/tuned/` | Momentum's baseline result was caused by its learning rate; a first 4-point grid left Momentum at the edge, so a lower factor was added for every optimizer to keep the budget equal | `experiments/tune_learning_rates.py`, `docs/member3_optimizers.md` §3.6 |
| 12 | 2026-11-29 | Experiments (Member 3) | Shuffle the optimizer execution order per seed | Stops machine-speed drift always penalising the same optimizer's timings | `optimizer_run_order`, `tests/test_experiments.py` |
| 13 | 2026-11-29 | Repository (Member 3) | Commit result CSV/JSON/MD/PNG files; ignore `best_weights.npz` and the `results/quick/` smoke tests | Results are report evidence; checkpoints are large and fully regenerable | `.gitignore` |
| 14 | 2026-11-29 | Data (Member 1 item, implemented by Member 3) | Record dataset provenance and units (supplied with the brief; units unspecified, treated as dimensionless); add explicit non-finite/negative checks; save the per-instance scale factors | Completes the dataset audit and documents that preprocessing is fitted per instance only | `audit_matrix`, `data/README.md` §1.5–1.6, `tests/test_data_pipeline.py` |
| 15 | 2026-11-29 | Evaluation (Member 3) | Validate reference labels and model tours against exact Held-Karp optima on all 75 test instances | 20 cities is within the feasible limit of an exact method (≈ 1 s per instance) | `src/routing/exact.py`, `experiments/validate_exact.py`, `tests/test_exact.py` |

## Changed assumptions

- **Timing can rank optimizers:** dropped. In both runs, machine-speed drift between seeds (up to ≈ 23%) exceeded the differences between optimizers (`docs/member3_optimizers.md` §3.5, §3.7).
- **High next-city accuracy implies good tours:** dropped. ≈ 71–73% accuracy still gives tours 23–27% above optimal and longer than Nearest Neighbour (`results/tuned/exact/`).
