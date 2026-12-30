Computational checks for the article

The checks run independently of LaTeX. The tested environment was
Python 3.12.16 with NumPy 2.3.5 and SymPy 1.14.0. In a fresh environment
install the versions in checks/requirements.txt. Run from the project root
with assertions enabled (no -O and no PYTHONOPTIMIZE).

    python -m pip install -r checks/requirements.txt
    python checks/verify.py

The driver runs all eleven checks in sequence. Add --jobs 3 to run up to
three concurrently. It limits BLAS threads and stops with a nonzero status
on failure. Allow several GB for dense arrays. The installed checks do not
require a network, QPU or external data. For individual checks use

    python checks/depolarization.py
    python checks/half_rank.py
    python checks/threshold.py
    python checks/variation.py --centers
    python checks/hierarchy.py
    python checks/trine.py
    python checks/apparatus.py
    python checks/leakage.py
    python checks/gap5.py
    python checks/dimensions.py
    python checks/normal_bound.py

gap5.py and seed5.json
  Section IV D, Appendix A, and Supplemental Material Section S1 (page S2).
  The global gap for k = 5, b = 1/10 lies between 2.80e-5 and 5.19655e-5.
  The second, tighter interval (5.19652e-5, 5.19655e-5) applies to the
  uniform Bayes excess in one fixed basis. The basis-free lower bound
  uses the slack, supported-sum, and commutator estimates. The shifted
  commutator Gram matrix uses a dyadic Cholesky proposal. All acceptance
  inequalities use integers and rational numbers. Printed decimals only
  illustrate the margins. The fixed-basis certificate uses integer arrays
  W (20 x 16), R and I (16 x 16) in seed5.json with denominator Q = 10^15.
  R and I are the real and imaginary parts of the uncorrected basis matrix.
  In the Gram test the symbol p denotes the scaled frame vector (bold p)
  and the separate local scale is 10^12. The verifier checks the Gram
  errors, costs and dual margins directly. It needs NumPy, not SciPy.

propose5.py (optional, outside the eleven checks)
  To repeat the numerical proposal in a new directory, run from the
  archive root with SciPy 1.17.0 and NumPy 2.3.5 installed

      mkdir new_basis
      cp checks/gap5.py new_basis/
      OPENBLAS_NUM_THREADS=1 python checks/propose5.py new_basis/seed5.json
      python new_basis/gap5.py

  The initial real factors use the deletion isometry at sine b sqrt(q_n),
  with q_n = 3/4. The basis starts at the identity. A normal perturbation
  of scale 0.001 uses seed 734. The limited-memory BFGS search acts on
  polar factors. Last digits and convergence can depend on the numerical
  libraries. Use the final verifier to test the exact inequalities.

dimensions.py
  Sections V, VI E, VIII B. Symbolic tests verify the unitary mapping of
  four generators, their scalar commutant and antiunitary, the nonreal
  cycle product for three operators, the supported-sum rank in dimension
  six and the rank and independence of four tetrahedral effects. The
  arguments about all dimensions and leaf counts are in the article.

depolarization.py
  Symbolic checks of Proposition 12. Positive variables cover the open
  ranges of p, eta and the third coefficient (eps in the code). Checks
  the contrast ordering and strict slack bound. For p = 3/4, eta = s = 1/2,
  omega_3 = 1/7 and nu = sqrt(21)/8, verifies the Clifford matrices, the exchange symmetry
  at zero noise, the block costs and dual slacks, the forced traces and
  the loss conversion in Eq. (3). The raw optimum is 9/70. The reported
  1/4 - sqrt(7)/160 is the unrestricted minimax risk of the normalized
  loss. It is not the difference of minimax risks. The no-real-optimum
  argument and the four-action simulation are proved in Sections V and IX.
  The total variation bound underlying Eq. (36) is checked symbolically
  and on 2,800 signal/POVM pairs, including both endpoints, balanced
  weights and vanishing contrast. Two block projections attain the bound
  for the constructed simulator. No tight minimax claim follows.

hierarchy.py
  Verifies 54 signed null-vector identities using rational parameters.
  Checks the two dense constructions in Table I with rotation sines 0.1
  and 0.02. Exact rational comparisons check the constants 1.21 and 258
  in Section IV B and the downward rounding of the two general lower bounds in
  Table I. The reported upper value is obtained by averaging a specified
  seed with deleted direction u_k, checked against the closed formula
  and the uniform constant 3/4 in Section IV C. Only the two 0.1 cases
  enter Table I. The dense calculations are
  numerical checks of the formulas in the article.

threshold.py
  Checks a four-outcome mixture in dimension 6. It verifies the symmetry,
  the scalar commutant and the mixture identity by exact matrix arithmetic.
  For dimensions 8 and 16 it tests the support and commutator maps. An
  approximate inverse is rounded to a dyadic grid. Integer residual bounds
  certify the inequalities. Exact fractions verify that the displayed
  spectral bounds alone imply both stated risk bounds in Section VI C.
  Floating-point output is for display alone.

apparatus.py
  Tests compressed informationally complete POVMs in sizes 2, 3 and 4,
  two tree reconstructions including singular branches, the leakage
  estimate using all events for several finite examples, and the two-stage
  projective construction for k=5 and k=13. The ideal number of levels and
  the universal lower bounds follow from the proofs in Section VIII.

trine.py
  Tests the derivative construction of Appendix B on four pairs with a
  centered difference and checks the symmetric intertwiner rank, including
  null controls. It also checks supported injectivity, the commutant and
  the balancing correction for a small model. In the n=12 example it
  evaluates a finite, depolarized perturbation along the balanced curve
  using a norm bound for the Choi correction. This last test uses the
  finite difference of the states themselves, not the channel tangent.
  No full Choi matrix is allocated. In the program P is a support
  projector, the complement of Q in the proof. q counts quaternionic
  pairs (half the complex dimension). In the article the complement
  dimension is m_c. The basis-search variables use the notation in S1.
  The small model validates block algebra only. Floating-point tests
  neither measure the asymptotic small risk nor certify genericity.

half_rank.py
  Exact verification for Appendix B, part 5. The default command reads
  cells.jsonl.gz and verifies all 375 closed cells. The first 230 cover
  [0,0.046] and the other 145 cover [0.046,0.075]. The two formulas are
  tested independently at their shared endpoint. All acceptance bounds
  for contraction and inertia, including both table rows, are checked
  using integers or exact fractions. Decimal output is diagnostic only.
  Q = 2^52, R/Q is the radius and CE/Q the utility error.

  The gzip file contains one JSON object per line in increasing cell order.
  Each record contains the index j, scale Q, and integer arrays divided
  by Q for interpretation. Polynomial degree increases along the first axis.
  roots  (3)         inverse square roots for 20, 2 and 10
  L      (6,2)       degree-five spin length approximants
  z      (7,56)      degree-six solution in parity coordinates
  M      (56,56)     inverse Jacobian proposal
  T      (6,8,8)     column frames for S1+E1, S2+E2, S1-E1, S2-E2, A-B, B

  SHA-256 of the bundled file
  ca8acc6f7238b767ecdf21d3ca6717ed036af3861b0812f252eb209c70a07916

  To reconstruct the proposals and verify them without the bundled file
      python checks/half_rank.py --regenerate
  To regenerate, verify and save to a fresh destination
      python checks/half_rank.py --export regenerated.jsonl.gz
  Numerical libraries may produce different valid integer proposals.
  The exact checks decide acceptance in both modes.

variation.py
  Separate floating-point implementation for the five-signal problem.
  A QR simplex frame and a three-effect solve without parity reduction give
  the physical sixteen-dimensional POVM. Four cases on each branch include
  both treatments of the shared endpoint. With --centers the same tests
  also run at the 375 cell centers. The checks test equalization,
  nullity of the prior constraints, rank of the symmetric intertwiner map,
  polar lift, differentiated optimality, risk correction and the Choi
  matrix of a nearby perturbation of the depolarizing channel. The sampled
  normal variation is independent of the deterministic nearest-orbit proof.
  These finite examples do not establish an interval or measure claim.

normal_bound.py
  Appendix B 4 and Supplemental Material Section S4. Build the three
  integer blocks of the reference tuple on four pairs. Form the real
  representation of the shifted Gram matrix, with weight two on each
  off-diagonal input coordinate. Check 72 leading principal minors by
  fraction-free elimination. This proves mu_sharp > 1/128. It does not
  solve the alignment optimization or certify a positive slope for
  either numerical example in Table S4.

leakage.py
  Uses variation.py for the unperturbed frame. First checks Eq. (B5)
  with a second-order change of the complement and a first-order input
  rotation. This control distinguishes the moving and initial frames.
  The five-state example at t = 0.035 uses the loss of Theorem 10.
  For a unitary channel and a symmetry-preserving unital channel at
  tau = 10^(-3), ..., 10^(-6), recompute the unrestricted Bayes optimum
  and equalizing prior. Check positivity, the dual slacks and the square
  root estimate in Theorem 13 on 288 settings. These include aligned
  dilations, random perturbations, and leakage values at both endpoints.
  The numerical Bayes excess uses the unrestricted least favorable prior.
  The analytic inequality holds at any prior, including the simulator's
  maximizing prior used in the proof. An exact dilation of an unrestricted
  minimax optimum gives an upper bound on critical leakage. The displayed
  ratios are numerical estimates for these dilations at finite noise.
  They do not determine the limiting slope or the minimax gap.
