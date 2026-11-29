| Tours                       | Mean tour cost | Mean gap vs optimum (%) | Optimal tours (%) |
| --------------------------- | -------------: | ----------------------: | ----------------: |
| Exact optimum (Held-Karp)   |         385.01 |                    0.00 |             100.0 |
| Nearest Neighbour           |         451.32 |                   17.15 |               0.0 |
| NN + 2-opt reference labels |         393.09 |                    2.08 |              42.7 |
| MLP + SGD                   |  490.71 ± 1.29 |            27.44 ± 0.31 |               0.0 |
| MLP + SGD + Momentum        |  481.40 ± 2.85 |            25.04 ± 0.81 |               0.0 |
| MLP + AdaGrad               |  474.87 ± 7.96 |            23.32 ± 2.05 |               0.0 |
| MLP + RMSprop               |  484.87 ± 3.35 |            25.87 ± 0.93 |               0.0 |
| MLP + Adam                  |  479.87 ± 4.20 |            24.62 ± 1.11 |               0.0 |

| Stage (per 20-city instance) | Mean time (ms) |
| ---------------------------- | -------------: |
| Feature building             |           0.12 |
| Nearest neighbour            |           0.05 |
| Two opt                      |           0.38 |
| Held karp                    |         971.20 |
| Model decoding               |           0.70 |
