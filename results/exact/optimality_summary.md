| Tours                       | Mean tour cost | Mean gap vs optimum (%) | Optimal tours (%) |
| --------------------------- | -------------: | ----------------------: | ----------------: |
| Exact optimum (Held-Karp)   |         385.01 |                    0.00 |             100.0 |
| Nearest Neighbour           |         451.32 |                   17.15 |               0.0 |
| NN + 2-opt reference labels |         393.09 |                    2.08 |              42.7 |
| MLP + SGD                   |  490.71 ± 1.29 |            27.44 ± 0.31 |               0.0 |
| MLP + SGD + Momentum        |  529.56 ± 3.04 |            37.64 ± 0.78 |               0.0 |
| MLP + AdaGrad               |  495.85 ± 9.20 |            28.76 ± 2.36 |               0.0 |
| MLP + RMSprop               |  483.22 ± 2.77 |            25.53 ± 0.72 |               0.0 |
| MLP + Adam                  |  479.55 ± 4.91 |            24.50 ± 1.26 |               0.0 |

| Stage (per 20-city instance) | Mean time (ms) |
| ---------------------------- | -------------: |
| Feature building             |           0.12 |
| Nearest neighbour            |           0.05 |
| Two opt                      |           0.36 |
| Held karp                    |         941.92 |
| Model decoding               |           0.74 |
