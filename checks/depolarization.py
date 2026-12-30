"""Exact checks and numerical tests for two depolarized Clifford blocks.

Use Python 3, SymPy and NumPy with assertions enabled. Identities for the
open parameter ranges and one full matrix example are exact. The numerical
checks independently test the simulator on a grid including limiting cases.
The exclusion of a real optimum and small-action simulation are analytic.
"""
from itertools import product

import numpy as np
import sympy as sp

Q, kron = sp.Rational, sp.kronecker_product
I2, I4, I8 = map(sp.eye, (2, 4, 8))
X, Y, Z = sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.diag(1, -1)
G = [kron(X, I2), kron(Z, I2), kron(Y, X), kron(Y, Z)]


def zero(matrix):
    assert matrix.applyfunc(sp.cancel) == sp.zeros(*matrix.shape)


def blocks(p, eta):
    a, b = [sp.factor((1-eta)*w + eta/2) for w in (p, 1-p)]
    return a, b, sp.factor((1-eta)*p/a), sp.factor((1-eta)*(1-p)/b)


def signs():
    # Positive x,t,z parametrize every allowed p, eta and epsilon.
    x, t, z = sp.symbols("x t z", positive=True)
    p, eta = (1+2*x)/(2+2*x), t/(1+t)
    a, b, u, v = blocks(p, eta)
    eps = sp.factor((u-v)/(u+v) * z/(1+z))
    assert sp.cancel(a+b-1) == 0
    assert sp.cancel(2*a*b*(u-v) - eta*(1-eta)*(2*p-1)) == 0
    # The last term bounds C_i,22 - C_3,22 below for i != 3.
    for value in (a, b, 1-u, u-v, v, eps, b*(u-v-eps*(u+v))):
        assert sp.factor(value).is_positive
    print("Open parameter ranges: block weights, contrasts and strict slack bound verified")


def variation_identity():
    # D_h is the difference between the first block and q times the
    # sum of the two blocks. The second block has the opposite difference.
    p, eta, s = sp.symbols("p eta s", real=True)
    a, t = (1-eta)*p + eta/2, s*(1-eta)
    q = (a+t*p)/(1+t)
    bound = eta*(1-eta)*s*(p-Q(1,2))/(1+t)
    assert sp.cancel(a-q+bound) == sp.cancel(t*(p-q)-bound) == 0
    for g in [sp.zeros(4), *G]:
        diff = ((a-q)*I4 + t*(p-q)*g)/4
        zero(diff + bound*(I4-g)/4)
        # Each (I-Gamma_h)/4 is a density, so the trace norm is bound.
        assert g.H == g and g.trace() == 0
        assert (I4-g).is_positive_semidefinite
    for symbol, value in [(p,Q(1,2)), (eta,0), (eta,1), (s,0)]:
        assert bound.subs(symbol,value) == 0
    print("Symbolic total-variation identity and four vanishing limits verified")


def variation_samples():
    rng = np.random.default_rng(502305)
    generators = np.array([np.array(g, complex) for g in [sp.zeros(4), *G]])
    theta = np.array(kron(I2, Y), complex)
    exchange = np.kron([[0,-1],[1,0]], theta)
    eye = np.eye(8)
    count, worst = 0, 0.
    for p, s, eta in product((.5,.50000001,.63,.75,.999999), (0.,.03,.5,.99999),
                             (0.,1e-8,.2,.5,.97,1-1e-8,1.)):
        states = np.array([(1-eta)*np.kron(np.diag([p,1-p]), (np.eye(4)+s*g)/4)
                           + eta*eye/8 for g in generators])
        t = s*(1-eta)
        q = ((1-eta)*p+eta/2+t*p)/(1+t)
        bound = eta*(1-eta)*s*(p-.5)/(1+t)
        assert 0 <= q <= 1 and bound >= 0
        for k in (2,5,11,None):
            if k is None:
                # The two block projections attain the TV bound for this
                # specific simulator. This says nothing about optimal risks.
                m = np.stack([np.diag([1]*4+[0]*4), np.diag([0]*4+[1]*4)]).astype(complex)
            else:
                v = rng.normal(size=(8*k,8)) + 1j*rng.normal(size=(8*k,8))
                v = np.linalg.qr(v)[0].reshape(k,8,8)
                m = v.conj().transpose(0,2,1) @ v
            x, y = m[:,:4,:4], m[:,4:,4:]
            n = q*x + (1-q)*y
            seed = np.zeros_like(m)
            seed[:,:4,:4] = n
            seed[:,4:,4:] = theta @ n.conj() @ theta.conj().T
            assert np.linalg.eigvalsh(seed).min() > -1e-13
            assert np.max(abs(seed.sum(0)-eye)) < 1e-13
            assert np.max(abs(exchange @ seed.conj() @ exchange.conj().T - seed)) < 1e-13
            diff = np.einsum("hij,aji->ha", states, m-seed)
            target = bound*np.einsum("hij,aji->ha", (generators-np.eye(4))/4, x-y)
            worst = max(worst, float(np.max(abs(diff-target))))
            tv = abs(diff).sum(1)/2
            assert np.max(tv) <= bound + 1e-13
            if k is None:
                assert np.max(abs(tv-bound)) < 1e-13
            count += len(states)
    assert worst < 1e-13
    print("TV tests for",count,"signal/POVM cases, largest identity error",worst)


def geometry():
    theta, real = kron(I2, Y), kron(I2, Z)
    zero(theta*theta.conjugate() + I4)
    zero(real*real.conjugate() - I4)
    for j, g in enumerate(G):
        zero(theta*g.conjugate()*theta.H - g)
        if j < 3:
            zero(real*g.conjugate()*real.H - g)
        for k, h in enumerate(G):
            zero(g*h + h*g - 2*int(j == k)*I4)
    # The only intertwiner is a multiple of theta, which is skew.
    comm = sp.Matrix.vstack(*(kron(g, I4) - kron(I4, g.T) for g in G))
    assert comm.rank() == 15 and theta.T == -theta
    # Before noise this exchange conjugation fixes N direct sum Theta(N).
    exchange = kron(sp.Matrix([[0, -1], [1, 0]]), theta)
    zero(exchange*exchange.conjugate() - I8)
    N = sp.Matrix(4, 4, sp.symbols("z:16"))
    seed = sp.diag(N, theta*N.conjugate()*theta.H)
    zero(exchange*seed.conjugate()*exchange.H - seed)
    # For <=4 actions the projected vectors in each block sum to zero,
    # so their span rotates into the three directions fixed by 'real'.
    h, l, delta = sp.sqrt(7)/4, sp.sqrt(7)/8, sp.sqrt(21)/8
    n = sp.Matrix([[sp.sqrt(3)/2, Q(1, 2), 0, 0], [-sp.sqrt(3)/2, Q(1, 2), 0, 0],
                   [0, -Q(3, 4), h, 0], [0, -Q(3, 4), -l, delta], [0, -Q(3, 4), -l, -delta]])
    P = []
    for row in n.tolist():
        g = sum((x*y for x, y in zip(row, G)), sp.zeros(4))
        proj = (I4+g)/2
        zero(proj*proj - proj)
        assert proj.H == proj and proj.trace() == 2
        for x, gen in zip(row, G):
            zero(proj*gen*proj - x*proj)
        P.append(proj)
    # Trace completeness against I and G. Invertibility forces every mass.
    A = sp.ones(5, 1).row_join(n).T
    masses = A.inv()*sp.Matrix([4, 0, 0, 0, 0])
    assert masses == 4*sp.Matrix([Q(3, 10)]*2 + [Q(2, 15)]*3)
    assert min(masses[:2]) > 1 and P[0].row_join(P[1]).rank() == 4
    return n, P, masses


def example():
    n, P, masses = geometry()
    p, eta, s, eps = Q(3, 4), Q(1, 2), Q(1, 2), Q(1, 7)
    a, b, u, v = blocks(p, eta)
    sigma = [I4/4] + [(I4+s*g)/4 for g in G]
    rho = [(1-eta)*sp.diag(p*w, (1-p)*w) + eta*I8/8 for w in sigma]
    assert all(r.trace() == 1 and r.is_positive_definite for r in rho)
    d = [1, 1, eps, 1, 1]
    c = -4*sp.diag(*d)*n/s
    c = (4*u*sp.Matrix(d) - c*sp.ones(4, 1)).row_join(c)
    C = [sum((x*r for x, r in zip(row, rho)), sp.zeros(8)) for row in c.tolist()]
    dual = sp.diag(sp.zeros(4), C[2][4:, 4:])
    lower = b*(u-v-eps*(u+v))
    assert lower == Q(1, 20)
    effects = []
    for i, proj in enumerate(P):
        g = 2*proj-I4
        zero(C[i] - d[i]*sp.diag(a*u*(I4-g), b*(u*I4-v*g)))
        # First slack vanishes exactly on P_i. Second vanishes for action 3
        # and otherwise dominates lower*I by a sum of positive projections.
        first = 2*a*d[i]*u*(I4-proj)
        second = sp.zeros(4) if i == 2 else lower*I4 + 2*b*v*(I4-proj+eps*P[2])
        zero(C[i] - dual - sp.diag(first, second))
        eff = sp.diag(masses[i]*proj/2, I4 if i == 2 else sp.zeros(4))
        zero((C[i]-dual)*eff)
        effects.append(eff)
    zero(sum(effects, sp.zeros(8)) - I8)
    assert dual.trace() == Q(9, 70)

    # Subtract column minima, equalize risks and verify Bayes coefficients.
    probs = sp.Matrix(5, 5, lambda i, h: (effects[i]*rho[h]).trace().expand())
    assert min(probs) > 0 and sp.ones(1, 5)*probs == sp.ones(1, 5)
    minima = sp.Matrix([[min(c[:, h]) for h in range(5)]])
    B = c - sp.ones(5, 1)*minima
    risks = sp.ones(1, 5)*B.multiply_elementwise(probs)
    assert min(risks) > 0
    assert sp.expand(sum(risks)+sum(minima)-dual.trace()) == 0
    scaled = B*sp.diag(*(1/r for r in risks))
    ell = max(scaled)
    loss, prior = scaled/ell, risks/sum(risks)
    assert max(loss) == 1 and all(min(loss[:, h]) == 0 for h in range(5))
    zero(sp.ones(1, 5)*loss.multiply_elementwise(probs)*ell - sp.ones(1, 5))
    zero(loss*sp.diag(*prior)*ell*sum(risks) - B)
    print("Exact 8D example: forced traces", list(masses), "raw optimum", dual.trace())
    print("Normalized minimax risk", sp.simplify(1/ell))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    signs()
    example()
    variation_identity()
    variation_samples()
