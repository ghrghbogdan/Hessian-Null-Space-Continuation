# Fig. 2 replication: walk endpoints

| Arm | Source | Walks | Steps | Held-out prediction match | CKA to anchor | Weight distance | Stable fixed points (median, range) |
|---|---|---|---|---|---|---|---|
| undirected | ours | 15 | 600 | 99.9 ± 0.096 % | 0.867 ± 0.033 | 1.36 ± 0.068 | 2 (1–7) |
| undirected | paper | 15 | 599 | 99.9 ± 0.094 % | 0.893 ± 0.032 | 1.35 ± 0.068 | 4 (1–7) |
| flattest direction | ours | 5 | 600 | 99.8 ± 0.14 % | 0.95 ± 0.01 | 3.42 ± 1.9 | 3 (1–5) |
| flattest direction | paper | 5 | 599 | 100 ± 0.034 % | 0.921 ± 0.0085 | 4.29 ± 1.6 | 3 (0–5) |
| CKA-steered | ours | 15 | 600 | 100 ± 0.0039 % | 0.158 ± 0.033 | 0.82 ± 0.043 | 8 (5–8) |
| CKA-steered | paper | 15 | 600 | 100 ± 0.0024 % | 0.16 ± 0.043 | 0.809 ± 0.05 | 7 (4–8) |
| DSA-steered | paper | 15 | 1093 | 99.7 ± 0.23 % | 0.459 ± 0.063 | 0.67 ± 0.16 | 24 (0–47) |

Independently trained networks (seeds 5–14, 45 pairs): CKA 0.909 ± 0.032, weight distance 1.4 ± 0.04.

CKA is measured on the first 32 trials of the 128-trial, 50-step batch the steered walks preserve; prediction match on 256 held-out trials of 100 steps. Values are mean ± s.d. over walks.
