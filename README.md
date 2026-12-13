# NeuroRoute

**A NumPy neural network that learns to build routes, and a fair benchmark of five optimizers.**

![Python 3.14](https://img.shields.io/badge/python-3.14-black) ![NumPy only](https://img.shields.io/badge/core-NumPy%20only-black) ![Tests](https://img.shields.io/badge/tests-37%20passing-black)

NeuroRoute tackles the Travelling Salesperson Problem (TSP): visit every city once and return to the start at the lowest cost. A multilayer perceptron (MLP) looks at the current city, the visited cities, and the distances, then picks the next city. We trained the same network with SGD, SGD + Momentum, AdaGrad, RMSprop, and Adam under identical conditions to see how the optimizer changes the result.

The model, backpropagation, and all five optimizers are implemented in NumPy, with no deep learning framework.

## Results at a glance

**AdaGrad had the best average result**: highest test accuracy, fastest convergence, and the shortest model-built tours. Adam was a close second, within the variation between seeds.

| Optimizer | Learning rate | Test accuracy | Epochs to 65% validation accuracy | Mean tour cost |
| --- | ---: | ---: | ---: | ---: |
| **AdaGrad** | 0.015 | **72.87% ± 0.47** | **12.0** | **474.87** |
| Adam | 0.0003 | 72.40% ± 0.80 | 25.0 | 479.87 |
| RMSprop | 0.0003 | 71.04% ± 0.32 | 33.7 | 484.87 |
| SGD + Momentum | 0.005 | 70.95% ± 0.07 | 17.0 | 481.40 |
| SGD | 0.05 | 69.01% ± 1.13 | 21.7 | 490.71 |

<sub>Mean of three seeds (± sample standard deviation), 50 epochs, batch size 64. Each learning rate was chosen from five candidates using validation data only.</sub>

![Validation accuracy by epoch for the five tuned optimizers](docs/images/accuracy_vs_epochs.png)

## Architecture

![NeuroRoute pipeline from distance matrix to route comparison](docs/images/pipeline.png)

| Stage | What happens | Code |
| --- | --- | --- |
| Data | Audit the 100-city matrix, sample 500 instances of 20 cities, and label them with Nearest Neighbor + 2-opt | `src/data/` |
| Model | 60 inputs → 128 → 64 → 20 outputs, ReLU, softmax cross-entropy, 17,364 parameters | `src/models/` |
| Optimizers | Five update rules behind one `step()` interface | `src/optimizers/` |
| Training | Seeded mini-batches, best-validation checkpoint, per-epoch timing | `src/training/` |
| Routing | Masked decoding, tour validation, and an exact Held-Karp solver | `src/routing/` |
| Experiments | Benchmark, learning-rate tuning, charts, and optimality check | `experiments/` |

The **60 input features** are the current city (one-hot, 20), the visited mask (20), and the scaled distances from the current city (20).

## Quick start

```bash
git clone https://github.com/srimonishan/neuroroute-mlp.git
cd neuroroute-mlp
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/data/data_pipeline.py                    # build the dataset
python -m unittest discover -s tests -v             # run the 37 tests
python experiments/run_optimizers.py --quick        # smoke test
```

Reproduce the full results:

```bash
python experiments/run_optimizers.py                                  # baseline benchmark
python experiments/tune_learning_rates.py                             # tuning + tuned benchmark
python experiments/make_charts.py --results-dir results/tuned         # charts and tables
python experiments/validate_exact.py --results-dir results/tuned      # compare with the optimum
```

Recorded outputs are in [`results/`](results) (baseline) and [`results/tuned/`](results/tuned).

## What we learned

![Mean tour cost of the MLP routes and classical methods](docs/images/tour_cost.png)

- **Learning rate mattered more than the optimizer.** The gap between the best and worst optimizer fell from 10.5 to 3.9 points after equal tuning. Momentum alone gained 10.7 points.
- **Every route is valid, but none is optimal.** All 1,125 tours from the tuned models visit each city once. The AdaGrad tours average 23.3% above the exact optimum.
- **Classical heuristics still win on route cost.** Nearest Neighbor averages 17.2% above the optimum, and adding 2-opt brings it to 2.1%. Always picking the nearest unvisited city also matches 80.8% of the test labels, more than any of our networks.

**Limitations:** the model handles exactly 20 cities, all instances come from one 100-city map, and results use three seeds. Next steps are nearest-city rank features, 2-opt on the decoded tours, and an attention model for variable sizes.

## Team

| Member | Area | Contribution |
| --- | --- | --- |
| **Harsha Wijerathne** | Data | Dataset audit, 20-city instance generation, reference tours, input features, leakage-safe splits, and data documentation |
| **Zayd Isa Ahmed** | Model | Activations, dense layers, loss, backpropagation, gradient checks, route decoder, and tour validator |
| **Sri Monishan Robert Kumar** | Optimizers and experiments | Five optimizers, training loop, benchmarks, learning-rate tuning, charts, and exact solver |
| **Navarathnam Sri Ratheesh** | Evaluation, testing, and report | Independent local verification on Windows (data pipeline, 37/37 unit tests, full benchmarks, tuning, charts, and Held-Karp exact check), evaluation analysis, and finalized group report |

<sub>All 37 unit tests and full experiment pipelines were independently verified locally on Windows (Python 3.14.7, NumPy 2.5.3), reproducing all reported metrics for the finalized report.</sub>

## Documentation

- [Data pipeline](data/README.md)
- [MLP architecture and math](docs/member2_mlp_architecture.md)
- [Optimizers and experiment method](docs/member3_optimizers.md)
- [Decision log](docs/decisions.md)

<sub>Built for PUSL2099 Algorithms for Machine Learning.</sub>
