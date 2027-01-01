Title: Action thresholds for quantum decisions with mixtures of real measurements

Description: Exact bounds on the five-action gap, matrix tests for
the dimension thresholds, the depolarized two-copy decision, and
numerical tests of leakage. The code verifies all 375 interval
certificates for the five-state loss and reproduces the finite examples.

Documentation
  README.md                          Reproduction guide and article references
  checks/integrity.py                Verify the manifest with standard Python
  checks/figure_data.py              Recompute the coordinates for Figure 1
  data/coordinates.tex               Data for the figure in the article
  .gitattributes                     Preserve LF text and binary gzip data
  .gitignore                         Exclude local test environments and outputs

Contents of the R6 verification archive
  README.TXT                         This description and instructions
  checks/README.txt                  Test details and certificate format
  checks/requirements.txt            Python dependencies
  checks/verify.py                   Driver for eleven checks
  checks/cells.jsonl.gz              375 ordered records of integer arrays
  checks/hierarchy.py                Exclusion calculations in Table S1
  checks/gap5.py                     Both certified intervals in S1
  checks/seed5.json                  Fixed basis and real factor arrays
  checks/propose5.py                 Optional search with SciPy
  checks/dimensions.py               Exact checks for Sections V, VI E and VIII
  checks/threshold.py                Finite-dimensional certificates in S1
  checks/depolarization.py           Symbolic and numerical tests in S2
  checks/half_rank.py                Exact interval tests in S3
  checks/variation.py                Independent numerical tests in S3
  checks/leakage.py                  Dilation and moving-frame tests in S4
  checks/normal_bound.py             Reference tuple bound in S4
  checks/apparatus.py                Ancillary space and sequential readout
  checks/trine.py                    Derivatives and complementary effects
  reference_output.txt               Complete output from a reference run
  checks/s4_alignment.py             Reproduce Tables S4 and S5
  checks/s4_inputs.json              Fixed QR frame and channel matrices
  checks/scaling12.py                Numerical bounds in Table S7
  checks/scaling12.md                Derivation of the n = 12 test
  checks/allcounts.py                Extra calculations from Appendix C of the extended version (omitted from the submitted manuscript)
  data/*_reference.txt               Three additional reference runs
  data/interval_regeneration.txt     Fresh interval verification log
  data/original_SHA256SUMS.txt       Manifest from the public snapshot
  SHA256SUMS                         SHA-256 digests of the R6 files

Requirements and installation
  A 64-bit Python environment with NumPy and SymPy and several GB of free
  memory is recommended. The reference run used Python 3.12.16, NumPy 2.3.5,
  and SymPy 1.14.0. Extract the ZIP and run the following commands from
  the directory containing this file, preferably in a fresh environment.

      python checks/integrity.py
      python -m pip install -r checks/requirements.txt
      python checks/figure_data.py
      python checks/verify.py
      python checks/s4_alignment.py
      python checks/scaling12.py
      python checks/allcounts.py

  Keep Python assertions enabled. The checks run offline after installation.
  They require no external data or quantum hardware. For up to three
  concurrent checks, run python checks/verify.py --jobs 3. The order of the
  printed results can change in this mode. The default is sequential.
  A sequential reference run took about two minutes in the test environment.
  Runtime depends on hardware and concurrent load. reference_output.txt
  records that run in order. The optional basis search is separate.

Interpretation
  The original driver ends with "All eleven checks passed." Exact tests
  use integer or rational arithmetic for acceptance. Floating-point values,
  including the entries of Table S4, can vary with the numerical libraries.
  The 375 interval checks and the 383 pointwise runs have different roles.
  Only the interval calculation certifies coverage. Table S4 reports
  numerical dilations of the optimal measurements and does not determine the optimal leakage slope.

  The 72 leading minors in S4 certify a constant for the reference
  tuple in Appendix B 4. They do not certify either sampled channel.

  For the last row of Table I and the two intervals on page S2 of
  Section S1, run
      python checks/gap5.py
  No optimization software is needed for the stored certificate.
  For the exact interval calculation in Appendix B alone, run
      python checks/half_rank.py

  Detailed instructions for regenerating candidate integer coefficients
  are in checks/README.txt. The stored coefficients suffice for verification.
  On systems with sha256sum, verify the extracted files with
      sha256sum -c SHA256SUMS

Cite the R6 software release
  Wonjun Baek (2027). Verification code and certificates for Action thresholds
  for quantum decisions with mixtures of real measurements (R6). Zenodo.
  https://doi.org/10.5281/zenodo.25874547

Archived revision including license notices
  https://github.com/WonjunBaek/qdt-reproducibility/tree/8bfe861043e06d075c0c6d5c91ad3962227a4e72

The code and its documentation use the MIT License. The data and
certificates use CC BY 4.0. See LICENSE and LICENSE-DATA.md.
