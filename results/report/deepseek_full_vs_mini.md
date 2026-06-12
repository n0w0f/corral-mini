# Corral-mini out-of-sample check — `deepseek.v3.2`

A model **not** among the 6 systems corral-mini was selected from, benchmarked on the full task set of the 3 large environments. Does scoring only the corral-mini subset reproduce the full result?

## Coverage

Full: **94** tasks → mini: **37** tasks (39%).

| scope | full | mini |
|---|---|---|
| retro-L1 | 8 | 4 |
| retro-L2 | 8 | 4 |
| retro-L3 | 8 | 4 |
| spectra-L1 | 20 | 7 |
| spectra-L2 | 20 | 6 |
| wetlab-L1 | 10 | 4 |
| wetlab-L2 | 10 | 4 |
| wetlab-L3 | 10 | 4 |

## Pass@5

- Ranking (react vs tool_calling): **preserved** (Kendall τ = 1.00)
- Mean \|Δ\| per environment: **0.048**  (max 0.125)

| env | system | full | mini | Δ |
|---|---|---|---|---|
| retro | react | 0.542 | 0.417 | -0.125 |
| retro | tool_calling | 0.333 | 0.333 | +0.000 |
| spectra | react | 0.625 | 0.615 | -0.010 |
| spectra | tool_calling | 0.450 | 0.538 | +0.088 |
| wetlab | react | 0.700 | 0.750 | +0.050 |
| wetlab | tool_calling | 0.600 | 0.583 | -0.017 |

**Overall (item-weighted, macro over scopes):**

| system | full | mini |
|---|---|---|
| react | 0.628 | 0.595 |
| tool_calling | 0.468 | 0.486 |

## Average Score

- Ranking (react vs tool_calling): **preserved** (Kendall τ = 1.00)
- Mean \|Δ\| per environment: **0.060**  (max 0.150)

| env | system | full | mini | Δ |
|---|---|---|---|---|
| retro | react | 0.500 | 0.350 | -0.150 |
| retro | tool_calling | 0.283 | 0.250 | -0.033 |
| spectra | react | 0.385 | 0.338 | -0.047 |
| spectra | tool_calling | 0.235 | 0.292 | +0.057 |
| wetlab | react | 0.400 | 0.450 | +0.050 |
| wetlab | tool_calling | 0.313 | 0.333 | +0.020 |

**Overall (item-weighted, macro over scopes):**

| system | full | mini |
|---|---|---|
| react | 0.419 | 0.378 |
| tool_calling | 0.272 | 0.292 |
