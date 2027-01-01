# Three-action exclusion at n = 12

Run `python checks/scaling12.py` from the companion root. The program uses NumPy and prints two **floating-point diagnostics** for the minimax gap divided by the square of the noise strength. It evaluates formulas for a lower and an upper bound at four nonzero strengths. The optimization, spectra and singular values have no interval enclosures. The diagnostics do not measure the gap itself, prove its limit, or infer a measure statement from one channel.

## Full signal space and reduction

Use the list in the article with $n=12$, $D=64$, $r=768$, $b=1/10$, $p=1/n$, $Z_0=(2-p)r$ and spin coefficient $t$. Only labels 1, 2 and 3 have nonzero loss, with unit penalty for naming the true label. Set

$$
h=t\sqrt{2(1+p)/3}/Z_0,\qquad \alpha=1/128.
$$

As in Appendix B, the unperturbed uniform Bayes problem has a projective sector of dimension $3D=192$ and a trine sector of dimension $(n-3)D=576$. On the latter, choose the real trine columns

$$
v_1=(1,0)^T,\quad v_2=(-1,\sqrt3)^T/2,\quad v_3=(-1,-\sqrt3)^T/2.
$$

In spin coordinates, subtracting the common mean leaves the three states proportional to $I-2v_i v_i^T$ with coefficient $h$. The omitted mean is a scalar plus a multiple of $Y\otimes B$, where $Y$ is Pauli Y. Indeed its spin axis anticommutes with the two trine axes, so $B$ is a Hermitian involution odd under the antiunitary on the multiplicity space. Pair a basis of its positive eigenspace with the corresponding negative eigenvectors. This splits the multiplicity space into 144 pairs. The paired antiunitary acts by Pauli Y times conjugation on each pair.

Take three groups of four pairs, giving three 16-dimensional summands and leaving 264 unperturbed two-dimensional trines. In summand $s=0,1,2$, rotate the trine coordinates so that the vector for label $i$ is $v_{i+s}$, with indices modulo three. The rotations have determinant one and preserve $Y$. Thus all three summands have the same mean and cyclically permuted costs. The untouched projective and trine sectors require no numerical optimization.

## A fixed physical direction

Write $v_i^\perp=(-v_{i2},v_{i1})^T$ and

$$
G_i=I_{16}-2v_i v_i^T\otimes I_8,\qquad
B_i=(v_i v_i^{\perp T}+v_i^\perp v_i^T)\otimes A_i.
$$

Here $A_1=\operatorname{diag}(-3/2,-1/2,1/2,3/2)\otimes I_2$ and $A_3=0$. The Hermitian $A_2$ has zero diagonal blocks, upper blocks $I_2$ at $(1,j)$ for $j>1$, and $iX,iZ$ at $(2,3),(2,4)$, respectively. Its other upper blocks vanish. All $B_i$ are traceless and paired.

Let $\Delta_i$ act as $B_{i+s}$ on summand $s$ and vanish elsewhere. Put $\Delta_4=-\sum_{i=1}^3\Delta_i$ and all later changes equal to zero. With $Z_j$ the Hilbert–Schmidt duals of the original thirteen signals within their span, choose

$$
\Psi(H)=\operatorname{tr}(H)I/r+\alpha h\sum_{j=1}^4\operatorname{tr}(Z_jH)\Delta_j,
\qquad \Phi_\tau=(1-\tau)\mathrm{id}+\tau\Psi.
$$

The map is paired and trace preserving. It is unital because $\operatorname{tr} Z_j=r/13$ and the changes sum to zero. To check complete positivity use the signal Gram matrix

$$
D_{ij}=r(4-4p+p c_{ij}^2+t^2c_{ij})/Z_0^2,\qquad
c_{ij}=(1+p)\delta_{ij}-p.
$$

Its least eigenvalue exceeds $rp(1-p^2)/Z_0^2$. Hence $\|Z_j\|\le\sqrt{(D^{-1})_{jj}}<186$. Block row sums give $\|A_2\|\le3$ and $\sum_{j=1}^4\|\Delta_j\|\le 3\cdot3+4.5$. Since $t\le (1-p)b$, we have $h<0.000054$. Thus the unnormalized Choi correction has norm below $186\cdot13.5\cdot0.000054/128<1/r$, the depolarizing margin. The program also evaluates a tighter floating-point estimate using the actual norms. No full Choi matrix is needed.

## Uniform prior and excess

On one moving summand the cost matrices, after subtracting the common mean and dividing by $(1-\tau)h/3$, are

$$
C_i=G_i+\alpha\tau B_i/(1-\tau).
$$

The code solves this 16-dimensional problem by alternating spectral projection and an affine completeness update with a dual correction. It checks completeness, the primal ranks, dual slack spectra and complementary slackness. The other two summands use cyclic copies of the solution. Their combined risk is the same for each active label. The original projective optimum and the untouched trines also equalize their respective contributions by symmetry. The uniform Bayes optimum therefore attains the unrestricted minimax risk. The initial optimum is a seed and likewise equalizes all three risks. The restricted minimax risk is at least its restricted uniform Bayes value, which suffices for the lower bound.

Let $S_i$ be the reduced dual slacks and $E$ the reduced optimum. The old effects on this summand are $E_i^0=2v_i v_i^T\otimes I_8/3$. Summing three cyclic copies cancels the prior weight. The initial seed gives the upper bound

$$
U=(1-\tau)h\sum_i\operatorname{tr}(S_i E_i^0).
$$

The code evaluates squared amplitudes on the positive slack eigenspaces to avoid subtracting nearly equal risks.

## A local obstruction to a real basis

The projective sector yields three scalar block types, one indicator for each action. The remaining unperturbed trines give the type $(2v_i v_i^T/3)_i$. For each of these types and each of the three cyclic copies $F$ of $E$, take the least singular value in Frobenius norms of

$$
L\longmapsto (E_iL-L\overline{F_i})_i.
$$

Restrict to complex symmetric $L$ for the diagonal block $F=E$ only, using normalized symmetric matrix units. Write $\mu$ for the minimum of the seven singular values. If the full optimal tuple is $E^{\rm full}$ and $JK$ is any conjugation with symmetric unitary part $J$, then each moving row block of $J$ has squared Frobenius norm 16. Each diagonal subblock is symmetric. The same seven singular values apply to all three moving row blocks after relabeling. Thus

$$
48\mu^2\le\sum_i\|E_i^{\rm full}J-J\overline{E_i^{\rm full}}\|_F^2
\le4\|E^{\rm full}-M\|_F^2
$$

for every seed $M$ fixed by $JK$. The bound includes arbitrary mixing of moving and untouched subspaces by a conjugation.

Let $q$ be the largest pairwise support overlap in operator norm, including $1/2$ for an untouched trine and zero for the projective sector. The squared supported-sum singular value is at least $s=1-2q^2$ because each cross inner product of supported matrices is bounded in absolute value by $q^2$ times their Frobenius norms. For the original projective sector the slack bound follows by restriction to the kernel of the label frame and the min–max principle as in Appendix B. With $\lambda_+$ the smallest positive reduced slack eigenvalue, the full Bayes slack floor is at least

$$
\gamma=\frac{1-\tau}{3}\min\left\{\frac{(1-2p)/3-2t}{Z_0},\ 2h,\ h\lambda_+\right\}.
$$

Apply the compression estimate of the article with three actions and then use linearity over mixtures. Whenever $s>0$, the lower bound is

$$
L=\frac{48\gamma\mu^2}{4(2+6/s)}.
$$

The output columns are $\tau$, $\mu/\tau$, $L/\tau^2$, $U/\tau^2$ and the largest checked optimality residual on the reduced problem. The residual is a solver diagnostic, not a rigorous error bar for the singular values.
