# Numerical errors for pearson-py 0.2.0b1 · 2026-12-17

Each run passed all 104 explicit laws across 13 families with no warnings.
Each cell is the largest error for that family. The limit applies to each individual
measurement before rounding. The last row names the first case attaining the overall
maximum in grid order, omitting the common `python_` prefix.

These are local measurements on the specified grid. The package version alone
does not identify this build. The SHA-256 of the sorted source hash map is
`05ef9306d78b9f2e9be81549e393de84def98bd578e8006830b9b8aa4a45641b`.

See [metric definitions and reproduction](NUMERICAL_VALIDATION.md#reading-the-error-tables)
and the [parameter grid](../pearson_py/tests/public_reference_cases.py).

## Run 1 · SciPy 1.15.3 and NumPy 2.1.3

Python 3.13.5, mpmath 1.3.0, Darwin arm64,
52 fraction bits in NumPy long double.
Report SHA-256 `730e828518185a2c453d1970e3095053644dfde80077fb4b53f93bd097a2618d`.

### Values and inverses

| Family | PDF rel. | CDF abs. | PPF prob. | Rebuilt prob. | CDF + SF |
|---|---:|---:|---:|---:|---:|
| **Limit** | 2e-08 | 2e-10 | 2e-09 | 2e-08 | 2e-12 |
| NORMAL | 0 | 0 | 5.551e-17 | 5.551e-17 | 0 |
| I | 8.964e-16 | 1.110e-16 | 1.353e-15 | 1.353e-15 | 4.441e-16 |
| II | 2.172e-15 | 2.220e-16 | 1.166e-15 | 1.166e-15 | 2.220e-16 |
| III | 0 | 0 | 3.331e-16 | 3.331e-16 | 0 |
| IV | 2.940e-15 | 2.220e-16 | 4.542e-13 | 4.543e-13 | 0 |
| V | 0 | 0 | 1.443e-15 | 1.443e-15 | 0 |
| VI | 0 | 0 | 3.331e-16 | 5.551e-16 | 3.331e-16 |
| VII | 0 | 0 | 5.387e-13 | 5.387e-13 | 1.110e-16 |
| VIII | 7.390e-11 | 1.331e-13 | 1.319e-13 | 1.825e-13 | 1.110e-16 |
| IX | 2.526e-11 | 5.884e-14 | 8.271e-14 | 1.726e-13 | 0 |
| X | 0 | 0 | 1.366e-16 | 1.366e-16 | 0 |
| XI | 1.396e-15 | 0 | 1.461e-15 | 2.227e-15 | 0 |
| XII | 1.711e-15 | 1.110e-16 | 4.441e-16 | 4.996e-16 | 3.331e-16 |
| Worst case | VIII_01 | VIII_01 | VII_00 | VII_00 | I_04 |

### Tails, moments and draws

| Family | Tail rel. | Log tail abs. | Statistics | Raw moments | Mismatches |
|---|---:|---:|---:|---:|---:|
| **Limit** | 2e-10 | 2e-10 | 2e-10 | 2e-12 | 0 |
| NORMAL | 6.994e-15 | 0 | 0 | 0 | 0 |
| I | 6.661e-16 | 0 | 0 | 2.136e-16 | 0 |
| II | 4.441e-16 | 0 | 0 | 0 | 0 |
| III | 3.109e-15 | 7.105e-15 | 0 | 0 | 0 |
| IV | 1.021e-14 | 1.421e-14 | 1.696e-16 | 0 | 0 |
| V | 5.884e-15 | 7.105e-15 | 6.939e-18 | 0 | 0 |
| VI | 8.882e-16 | 0 | 4.974e-16 | 0 | 0 |
| VII | 3.997e-15 | 0 | 0 | 0 | 0 |
| VIII | 0 | 0 | 0 | 0 | 0 |
| IX | 1.110e-16 | 0 | 1.897e-16 | 0 | 0 |
| X | 1.110e-16 | 0 | 0 | 0 | 0 |
| XI | 3.775e-15 | 7.105e-15 | 1.110e-16 | 0 | 0 |
| XII | 4.441e-16 | 0 | 1.452e-16 | 0 | 0 |
| Worst case | IV_02 | IV_02 | VI_04 | I_01 | All zero |

### Integrated density

| Family | Mass | Mean | Variance | Skewness | Kurtosis |
|---|---:|---:|---:|---:|---:|
| **Limit** | 1e-06 | 1e-06 | 1e-05 | 0.0001 | 0.001 |
| NORMAL | 2.465e-14 | 3.997e-15 | 1.332e-14 | 8.438e-15 | 1.821e-14 |
| I | 4.441e-15 | 6.140e-14 | 3.414e-15 | 1.188e-13 | 2.220e-13 |
| II | 6.661e-16 | 1.110e-16 | 2.109e-15 | 2.550e-16 | 2.665e-15 |
| III | 1.776e-15 | 4.441e-16 | 7.105e-15 | 7.994e-15 | 2.220e-14 |
| IV | 4.285e-14 | 1.883e-13 | 1.343e-12 | 1.537e-13 | 2.743e-12 |
| V | 8.549e-15 | 1.443e-14 | 3.816e-16 | 2.292e-13 | 1.315e-12 |
| VI | 4.441e-16 | 1.332e-15 | 4.441e-16 | 7.105e-15 | 1.421e-14 |
| VII | 8.660e-15 | 0 | 1.350e-13 | 6.969e-17 | 4.805e-13 |
| VIII | 5.396e-14 | 4.441e-14 | 5.216e-13 | 4.538e-14 | 2.016e-13 |
| IX | 1.199e-14 | 9.739e-14 | 8.188e-15 | 2.448e-13 | 3.566e-13 |
| X | 2.220e-16 | 2.220e-16 | 2.220e-16 | 8.882e-16 | 3.553e-15 |
| XI | 1.454e-14 | 3.975e-14 | 2.776e-15 | 3.020e-13 | 2.174e-12 |
| XII | 4.441e-16 | 4.441e-16 | 5.551e-17 | 2.720e-15 | 2.665e-15 |
| Worst case | VIII_00 | IV_03 | IV_03 | XI_00 | IV_00 |

## Run 2 · SciPy 1.18.1 and NumPy 2.5.3

Python 3.13.5, mpmath 1.4.1, Darwin arm64,
52 fraction bits in NumPy long double.
Report SHA-256 `a7c8e861d49d9646a421fb7205905416d5765134a9219a95222798664a7d5ae9`.

### Values and inverses

| Family | PDF rel. | CDF abs. | PPF prob. | Rebuilt prob. | CDF + SF |
|---|---:|---:|---:|---:|---:|
| **Limit** | 2e-08 | 2e-10 | 2e-09 | 2e-08 | 2e-12 |
| NORMAL | 0 | 0 | 5.551e-17 | 5.551e-17 | 0 |
| I | 8.964e-16 | 1.110e-16 | 1.354e-15 | 1.354e-15 | 4.441e-16 |
| II | 2.172e-15 | 2.220e-16 | 1.166e-15 | 1.166e-15 | 2.220e-16 |
| III | 0 | 0 | 3.331e-16 | 3.331e-16 | 0 |
| IV | 2.741e-15 | 3.331e-16 | 4.544e-13 | 4.544e-13 | 0 |
| V | 0 | 0 | 1.443e-15 | 1.443e-15 | 0 |
| VI | 0 | 0 | 3.331e-16 | 6.661e-16 | 3.331e-16 |
| VII | 0 | 0 | 1.110e-16 | 1.388e-16 | 0 |
| VIII | 7.390e-11 | 1.331e-13 | 1.319e-13 | 1.825e-13 | 1.110e-16 |
| IX | 2.526e-11 | 5.884e-14 | 8.271e-14 | 1.726e-13 | 0 |
| X | 0 | 0 | 1.366e-16 | 1.366e-16 | 0 |
| XI | 1.396e-15 | 0 | 1.461e-15 | 2.227e-15 | 0 |
| XII | 1.711e-15 | 1.110e-16 | 4.441e-16 | 4.996e-16 | 3.331e-16 |
| Worst case | VIII_01 | VIII_01 | IV_00 | IV_00 | I_04 |

### Tails, moments and draws

| Family | Tail rel. | Log tail abs. | Statistics | Raw moments | Mismatches |
|---|---:|---:|---:|---:|---:|
| **Limit** | 2e-10 | 2e-10 | 2e-10 | 2e-12 | 0 |
| NORMAL | 6.994e-15 | 0 | 0 | 0 | 0 |
| I | 6.661e-16 | 0 | 0 | 2.136e-16 | 0 |
| II | 4.441e-16 | 0 | 0 | 0 | 0 |
| III | 3.109e-15 | 7.105e-15 | 0 | 0 | 0 |
| IV | 1.021e-14 | 1.421e-14 | 1.696e-16 | 0 | 0 |
| V | 5.884e-15 | 7.105e-15 | 6.939e-18 | 0 | 0 |
| VI | 6.661e-16 | 0 | 4.974e-16 | 0 | 0 |
| VII | 5.551e-16 | 0 | 0 | 0 | 0 |
| VIII | 0 | 0 | 0 | 0 | 0 |
| IX | 1.110e-16 | 0 | 1.897e-16 | 0 | 0 |
| X | 1.110e-16 | 0 | 0 | 0 | 0 |
| XI | 3.775e-15 | 7.105e-15 | 1.110e-16 | 0 | 0 |
| XII | 4.441e-16 | 0 | 1.452e-16 | 0 | 0 |
| Worst case | IV_02 | IV_02 | VI_04 | I_01 | All zero |

### Integrated density

| Family | Mass | Mean | Variance | Skewness | Kurtosis |
|---|---:|---:|---:|---:|---:|
| **Limit** | 1e-06 | 1e-06 | 1e-05 | 0.0001 | 0.001 |
| NORMAL | 2.209e-14 | 3.775e-15 | 7.994e-15 | 9.548e-15 | 1.910e-14 |
| I | 4.441e-15 | 6.140e-14 | 3.414e-15 | 1.188e-13 | 2.220e-13 |
| II | 6.661e-16 | 2.220e-16 | 1.554e-15 | 2.484e-15 | 1.332e-15 |
| III | 1.776e-15 | 4.441e-16 | 7.105e-15 | 7.994e-15 | 2.220e-14 |
| IV | 4.285e-14 | 1.883e-13 | 1.343e-12 | 1.537e-13 | 2.743e-12 |
| V | 8.549e-15 | 1.443e-14 | 3.816e-16 | 2.292e-13 | 1.315e-12 |
| VI | 2.220e-16 | 1.443e-15 | 5.551e-16 | 7.105e-15 | 1.421e-14 |
| VII | 8.660e-15 | 0 | 1.350e-13 | 6.969e-17 | 4.805e-13 |
| VIII | 1.188e-14 | 2.243e-14 | 6.404e-13 | 4.929e-14 | 2.489e-13 |
| IX | 1.199e-14 | 9.739e-14 | 8.188e-15 | 2.448e-13 | 3.566e-13 |
| X | 2.220e-16 | 2.220e-16 | 2.220e-16 | 8.882e-16 | 3.553e-15 |
| XI | 1.454e-14 | 3.975e-14 | 2.776e-15 | 3.020e-13 | 2.174e-12 |
| XII | 4.441e-16 | 4.441e-16 | 5.551e-17 | 2.720e-15 | 2.665e-15 |
| Worst case | IV_05 | IV_03 | IV_03 | XI_00 | IV_00 |
