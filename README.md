# Action thresholds for quantum decisions with mixtures of real measurements

This electronic supplement reproduces the finite examples and verifies the integer certificates for the article. It includes eleven scientific checks, the plotting coordinates for Fig. 1 and a reference run.

## Reproduce the results

Start in the directory containing this README, whether using the repository or the submitted ZIP. Use 64-bit Python 3.12 and allow several GB of free memory. The reference run took approximately two minutes on a CPU. The checks run offline once the dependencies are installed.

```sh
python -m venv .venv
source .venv/bin/activate
python checks/integrity.py
python -m pip install -r checks/requirements.txt
python checks/figure_data.py
python checks/verify.py
```

In Windows PowerShell activate with `.\.venv\Scripts\Activate.ps1` in place of the second command. If the Python executable is named `python3`, use it for the first command. Keep assertions enabled. Do not pass `-O` or set `PYTHONOPTIMIZE`.

The final line of the scientific suite is **All eleven checks passed.** A failed test returns a nonzero exit status. The [reference output](reference_output.txt) records a sequential run. The optional `--jobs 3` flag on the driver changes the order of the output and increases peak memory use. Small floating-point differences across machines are expected.

The reference environment used Python 3.12.16, NumPy 2.3.5, SymPy 1.14.0 and mpmath 1.3.0. SciPy 1.17.0 is needed only to repeat the optional basis search. No QPU, optimization service or external dataset is needed for verification.

## What each calculation establishes

| Article or supplement | Run from the repository root | Scope |
|---|---|---|
| Fig. 1 | `python checks/figure_data.py` | Check the discrete coordinates against the formulas in Theorems 2 and 5 and Corollary 6. |
| Table I and Table S1 | `python checks/hierarchy.py` | Exact scalar tests and numerical evaluations for deletion along a simplex vertex. |
| Sec. IV D, Appendix A and S1 | `python checks/gap5.py` | Exact certificates for the five-action gap and a fixed measurement basis. |
| Sec. VI C and S1 | `python checks/threshold.py` | Check finite-dimensional witness matrices and rational inequalities. |
| Secs. V, VI E and VIII | `python checks/dimensions.py` | Exact matrix checks for finite models. |
| Sec. VIII | `python checks/apparatus.py` | Numerical tests of the dilation and readout constructions. |
| Proposition 12 and S2 | `python checks/depolarization.py` | Symbolic calculations and 2,800 probability comparisons. |
| Appendix B 5 and S3 | `python checks/half_rank.py` | Exact coverage of 375 closed parameter cells, including both formulas at the switch. |
| Appendix B and S3 | `python checks/variation.py --centers` | 383 numerical runs using a separate implementation. |
| Appendix B | `python checks/trine.py` | Numerical tests of the trine construction and its derivatives. |
| Theorem 13 and S4 | `python checks/leakage.py` | Finite-noise checks on 288 settings. |
| Appendix B 4 and S4 | `python checks/normal_bound.py` | Exact test of 72 leading principal minors for the reference tuple. |

The figure and integrity checks are separate from the eleven scientific checks. The theorem proofs are in the article. See [the technical notes](checks/README.txt) for the certificate layout, notation, and the optional basis search.

## Interpretation

- For five actions at rotation sine 0.1 the **global minimax gap** lies strictly between 2.80 × 10⁻⁵ and 5.19655 × 10⁻⁵. The narrower interval in S1 concerns one fixed basis. Only its upper endpoint bounds the global gap from above.
- Only the integer interval calculation certifies the entire parameter interval in Appendix B 5. A collection of numerical runs cannot establish coverage.
- A dilation attaining the unrestricted minimax optimum provides an upper bound on the critical leakage. Table S4 gives finite-noise estimates. The limiting coefficients in Theorems 10 and 13 require the analytic proofs. The reference tuple bound does not certify the two sampled channels.

## Data and regeneration

| Input | Role |
|---|---|
| [cells.jsonl.gz](checks/cells.jsonl.gz) | 375 ordered records of integer arrays for the interval tests. |
| [seed5.json](checks/seed5.json) | Integer basis and factor arrays for the fixed-basis certificate. |
| [coordinates.tex](data/coordinates.tex) | Input data for the drawing supplied with the article's TeX sources. |

The following commands provide independent reconstruction options. Each export requires a new output path.

```sh
python checks/half_rank.py --regenerate
python checks/half_rank.py --export regenerated.jsonl.gz
python checks/figure_data.py --output coordinates-copy.tex
```

The first command verifies fresh proposals without reading the stored interval data. The second additionally writes the proposals after successful verification. Different linear algebra libraries may produce different valid proposals. Exact inequalities determine acceptance.

[SHA256SUMS](SHA256SUMS) lists all distributed files except the manifest itself. To identify a repository snapshot in a report, record its full commit ID with `git rev-parse HEAD` and retain the manifest. A submitted ZIP can be checked directly with `python checks/integrity.py` even without Git.
