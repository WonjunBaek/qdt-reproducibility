# Action thresholds for quantum decisions with mixtures of real measurements

[**R6 on Zenodo**](https://doi.org/10.5281/zenodo.25874547) · [Archived GitHub revision](https://github.com/WonjunBaek/qdt-reproducibility/tree/8bfe861043e06d075c0c6d5c91ad3962227a4e72) · [Citation](CITATION.cff) · [Licenses](LICENSE-DATA.md)

The verification package contains integer certificates, Python checks, figure coordinates and reference results. The R6 additions reproduce Tables S4, S5 and S7.

**Note for readers.** The submitted manuscript contains only Appendices A and B. The optional Appendix C calculations from the extended version are provided separately in `checks/allcounts.py`.

## Cite this release

Wonjun Baek (2027). *Verification code and certificates for Action thresholds for quantum decisions with mixtures of real measurements* (Version R6) [Computer software]. Zenodo. [10.5281/zenodo.25874547](https://doi.org/10.5281/zenodo.25874547)

Use the R6 DOI above to reproduce the paper. The [all-versions DOI](https://doi.org/10.5281/zenodo.25874546) follows the latest release. The [MIT License](LICENSE) covers the verification code and its documentation. The [CC BY 4.0 notice](LICENSE-DATA.md) identifies the data, certificates and reference outputs.

For a copy of the archived files, download `QDT_R6_PRA_Verification.zip` and the two license notices from [Zenodo](https://zenodo.org/records/25874547). After extraction, verify the ZIP contents with `python checks/integrity.py`. The ZIP and this repository each have their own manifest because the repository includes this citation update. The verification scripts, inputs and output files are identical. The [original manifest](data/original_SHA256SUMS.txt) identifies the [pre-R6 suite](https://github.com/WonjunBaek/qdt-reproducibility/tree/42574fb579e9ab049261a7784fa6be348bff39fd).

## Locate the two certificate inputs

- Proposition 3 and Table I use [checks/seed5.json](checks/seed5.json) with [checks/gap5.py](checks/gap5.py).
- Theorem 10 at n = 4 and Appendix B 5 use [checks/cells.jsonl.gz](checks/cells.jsonl.gz) with [checks/half_rank.py](checks/half_rank.py). See Table IV for rigorous margins and Table S3 for numerical summaries.
- Table S6 in the supplement maps individual claims to commands. The analytic derivations and error bounds remain part of the proof.

## Reproduce the results

Start in the directory containing this README, after extracting the R6 archive. Use 64-bit Python 3.12 and allow several GB of free memory. The reference run took approximately two minutes on a CPU. The checks run offline once the dependencies are installed.

```sh
python -m venv .venv
source .venv/bin/activate
python checks/integrity.py
python -m pip install -r checks/requirements.txt
python checks/figure_data.py
python checks/verify.py
python checks/s4_alignment.py
python checks/scaling12.py
python checks/allcounts.py
```

In Windows PowerShell activate with `.\.venv\Scripts\Activate.ps1` in place of the second command. If the Python executable is named `python3`, use it for the first command. Keep assertions enabled. Do not pass `-O` or set `PYTHONOPTIMIZE`.

The final line of the original eleven-check driver is **All eleven checks passed.** A failed test returns a nonzero exit status. The [reference output](reference_output.txt) records a sequential run. The optional `--jobs 3` flag on the driver changes the order of the output and increases peak memory use. Small floating-point differences across machines are expected.

The reference environment used Python 3.12.16, NumPy 2.3.5, SymPy 1.14.0 and mpmath 1.3.0. SciPy 1.17.0 is needed only to repeat the optional basis search. No QPU, optimization service or external dataset is needed for verification.

## What each calculation establishes

| Article or supplement | Run from the archive root | Scope |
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
| Tables S4 and S5 | `python checks/s4_alignment.py` | Use frozen inputs, test the polar alignment and minimize over common multiplicity conjugations. |
| Table S7 | `python checks/scaling12.py` | Estimate the normalized bounds for one paired unital channel at n = 12. |
| Additional calculations (optional) | `python checks/allcounts.py` | Check scalar identities and matrix first variations at k = 3, 5, 7. |

The figure, integrity and three R6 commands run separately from the eleven-check driver. The theorem proofs are in the article. See [the technical notes](checks/README.txt) for the certificate layout, notation, and the optional basis search.

## Interpretation

- For five actions at rotation sine 0.1 the **global minimax gap** lies strictly between 2.80 × 10⁻⁵ and 5.19655 × 10⁻⁵. The narrower interval in S1 concerns one fixed basis. Only its upper endpoint bounds the global gap from above.
- Only the integer interval calculation certifies the entire parameter interval in Appendix B 5. A collection of numerical runs cannot establish coverage.
- A dilation attaining the unrestricted minimax optimum provides an upper bound on the critical leakage. Table S4 gives finite-noise estimates. The limiting coefficients in Theorems 10 and 13 require the analytic proofs. The reference tuple bound does not certify the two sampled channels.

## Additional calculations

The binary64 values in [checks/s4_inputs.json](checks/s4_inputs.json) freeze both the orthogonal completion of the simplex frame and the unitary used to define the two channels. Run s4_alignment.py even if the native QR signs on your platform differ from the original run. The script imports leakage.py and variation.py locally. It checks the polar factor using the effects alone, repeats the leakage evaluation using a complementary frame, and compares the output to rounded reference values. The search tolerance of 1e−9 applies to the objective under subdivision in floating point. Numerical errors are not enclosed. The search varies only a common conjugation on the two-dimensional multiplicity factor.

The [n = 12 derivation](checks/scaling12.md) describes the cyclic reduction, Choi bound and the two diagnostic estimates. The optional first-variation tests do not establish the existence or order of the gap.

Reference runs are in [data/s4_reference.txt](data/s4_reference.txt), [data/scaling12_reference.txt](data/scaling12_reference.txt) and [data/allcounts_reference.txt](data/allcounts_reference.txt). The interval regeneration log is in [data/interval_regeneration.txt](data/interval_regeneration.txt).

## Data and regeneration

| Input | Role |
|---|---|
| [cells.jsonl.gz](checks/cells.jsonl.gz) | 375 ordered records of integer arrays for the interval tests. |
| [seed5.json](checks/seed5.json) | Integer basis and factor arrays for the fixed-basis certificate. |
| [coordinates.tex](data/coordinates.tex) | Input data for the drawing supplied with the article's TeX sources. |

The following commands provide reconstruction options using the supplied verifier. Each export requires a new output path.

```sh
python checks/half_rank.py --regenerate
python checks/half_rank.py --export regenerated.jsonl.gz
python checks/figure_data.py --output coordinates-copy.tex
```

The first command verifies fresh proposals without reading the stored interval data. The second additionally writes the proposals after successful verification. Different linear algebra libraries may produce different valid proposals. Exact inequalities determine acceptance.

[SHA256SUMS](SHA256SUMS) lists all distributed files except the manifest itself. To identify a repository snapshot in a report, record its full commit ID with `git rev-parse HEAD` and retain the manifest. A submitted ZIP can be checked directly with `python checks/integrity.py` even without Git.
