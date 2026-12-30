"""Finite checks for the leakage argument with the five-state fixed loss.

Mix a unitary channel and a paired random-unitary channel separately with
the identity, following both the optimum and the prior.
Numerically check the primal-dual conditions and an explicit dilation. Its
leakage is an upper bound on the critical leakage, not a measurement of it.
The sampled excesses are at an unrestricted least favorable prior. No fit
to minimax gaps, generality claim or asymptotic proof is made here.
"""
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from variation import I, adj, check, combine, dot, optimum, paired, signals, sym

if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")


def op(a):
    return np.linalg.norm(a, 2)


def polar(a):
    u, _, vh = np.linalg.svd(a, full_matrices=False)
    return u @ vh


def blocks(v):
    return v.reshape(3, -1, 16)


def effects(v):
    return adj(blocks(v)) @ blocks(v)


def bayes(rho, loss, prior, anchor):
    """Use all complex entries, with no symmetry imposed on the solution."""
    assert min(prior) > 0
    costs = combine(loss * prior, rho)
    c = costs.mean(0) - costs
    c *= 4 / np.linalg.norm(c)
    dual = np.zeros_like(c)
    e = dual + I(16) / 3
    for _ in range(4000):
        w = e + c - dual.mean(0) + (I(16) - e.sum(0)) / 3
        s, q = np.linalg.eigh(w)
        new = (q * s.clip(min=0)[:, None, :]) @ adj(q)
        dual = new - w
        change = np.linalg.norm(new - e)
        e = new
        if change < 5e-14 and np.linalg.norm(e.sum(0) - I(16)) < 3e-13:
            break
    else:
        raise ArithmeticError("Projection iteration did not converge")
    assert s[:, 7].max() < 0 < s[:, 8].min()
    # Align each minimal row factor with its unperturbed real frame.
    x = np.sqrt(s[:, 8:])[:, :, None] * adj(q)[:, 8:, :]
    v = (polar(blocks(anchor) @ adj(x)) @ x).reshape(24, 16)
    check(effects(v), e)
    check(adj(v) @ v, I(16))
    y = sym((costs @ e).sum(0))
    slack = costs - y
    check(slack @ e)
    eig = np.linalg.eigvalsh(slack)
    check(eig[:, :8])
    assert eig[:, 8].min() > 1e-5
    risks = (loss * dot(e, rho)).sum(0)
    check(risks @ prior, y.trace())
    return risks[:-1] - risks[-1], v, slack


def compare(v, root):
    """C is ordinary conjugation, and the readout uses three row blocks."""
    check(adj(v) @ v, I(16))
    delta = op(v.conj() - v @ (adj(v) @ v.conj()))
    j = polar(adj(v) @ v.conj()) if delta < 1 - 1e-10 else I(16)
    check(j @ j.conj(), I(16))
    other = (v @ j).conj()
    seed = (effects(v) + effects(other)) / 2
    check(j @ seed.conj() @ adj(j), seed)
    assert op(other - v) <= np.sqrt(2) * delta + 2e-10
    x, z = blocks(v) @ root, blocks(other) @ root
    assert np.linalg.norm(z - x) <= np.sqrt(6) * delta + 2e-10
    excess = np.linalg.norm(x)
    seed_excess = np.linalg.norm([x, z]) / np.sqrt(2)
    check(seed_excess**2, np.trace((root @ root @ seed).sum(0)))
    assert seed_excess <= excess + np.sqrt(3) * delta + 2e-10
    return delta, excess, seed_excess


def positive_power(a, power):
    lam, vec = np.linalg.eigh(a)
    assert lam.min() > 1e-8
    return (vec * lam[..., None, :]**power) @ adj(vec)


def moving_lift(v0, w0, unitary):
    """Check Eq. (B5) against an input rotation invisible in the complement."""
    # For this test the row factors rotate on the right at first order.
    # The real target complement differs from the exact one at second order.
    w = w0.reshape(3, 8, 8)
    f = adj(w) @ w
    check(f.imag)
    direction = np.array([1., -1., 0.])[:, None, None] * I(8) / 20
    slopes = []
    for eps in (.01, .005, .0025):
        v = v0 @ polar(I(16) + eps * (unitary - adj(unitary)))
        check(adj(w0) @ v)
        target = f + eps**2 * direction
        new_w = (w @ positive_power(f, -.5) @ positive_power(target, .5))
        check(adj(new_w) @ new_w, target)
        new_w = new_w.reshape(24, 8)
        p = I(24) - new_w @ adj(new_w)
        new_v = p @ v @ positive_power(adj(v) @ p @ v, -.5)
        check(adj(new_v) @ new_v, I(16))
        check(adj(new_w) @ new_v)
        slopes.append([op(new_v - v) / eps**2, op(new_v - v0) / eps])
    slopes = np.array(slopes)
    assert slopes.min() > 1e-7 and np.max(slopes.max(0) / slopes.min(0)) < 1.05
    print("Moving-frame lift and input-rotation control passed.")


def main():
    rng = np.random.default_rng(394)
    rho0, rows, a = signals(.035, False)
    v0, w0, _ = optimum(a)
    b = rows - rows.min(0)
    r = (b * dot(effects(v0), rho0)).sum(0)
    loss = b / r
    loss /= loss.max()
    p = r / r.sum()
    u = np.linalg.qr(rng.normal(size=(16, 16)) + 1j*rng.normal(size=(16, 16)))[0]
    check(adj(u) @ u, I(16))
    moving_lift(v0, w0, u)
    # Averaging a channel with its antiunitary conjugate preserves unitality.
    up = paired(u)
    check(adj(up) @ up, I(16))
    out = u @ rho0 @ adj(u)
    mean = (out + up @ rho0 @ adj(up)) / 2
    check(paired(mean), mean)

    # A fixed numerical Jacobian proposes prior updates only. Independently
    # check equalization and complementarity at every accepted solution.
    def solve(rho, x):
        return bayes(rho, loss, p + np.r_[x, -x.sum()], v0)

    step = 1e-6
    jac = np.stack([(solve(rho0, e)[0] - solve(rho0, -e)[0]) / (2*step)
                    for e in step * I(4)], axis=1)
    for kind, moved in [("unitary", out), ("paired unital", mean)]:
        print("Channel direction", kind)
        ratios = []
        for tau in (1e-3, 1e-4, 1e-5, 1e-6):
            rho = (1 - tau)*rho0 + tau*moved
            x = np.zeros(4)
            for _ in range(14):
                error, v, slack = solve(rho, x)
                if np.linalg.norm(error) < 1e-12:
                    break
                x -= np.linalg.solve(jac, error)
            check(error, tol=1e-12)
            ev, q = np.linalg.eigh(slack)
            assert ev.sum() <= 3
            root = (q[:, :, 8:] * np.sqrt(ev[:, None, 8:])) @ adj(q[:, :, 8:])
            check(root @ root, slack)
            delta, excess, seed = compare(v, root)
            assert excess < 1e-10
            assert delta <= 2 * op(v - v0) + 2e-10
            ratios.append([delta / tau, seed / tau])
            print("tau", tau, "aligned leakage/tau", delta/tau,
                  "sqrt(symmetrized excess)/tau", seed/tau)
            # Zero leakage and a maximally incompatible embedding.
            assert compare(v0, root)[0] < 1e-10
            maximal = np.vstack([np.vstack([z, 1j*z]) for z in blocks(v0)]) / np.sqrt(2)
            check(compare(maximal, root)[0], 1.)
            # Nonoptimal settings, including a pure input basis rotation.
            assert compare(v0 @ u, root)[0] < 1e-10
            for scale in (1e-7, 1e-4, .1, 1):
                for _ in range(8):
                    n = rng.normal(size=v.shape) + 1j*rng.normal(size=v.shape)
                    compare(polar(v + scale*n), root)
        ratios = np.array(ratios)
        assert ratios.min() > 1e-6
        assert np.max(ratios.max(0) / ratios.min(0)) < 1.1
    print("Aligned dilation and square-root bounds passed for 288 settings.")


if __name__ == "__main__":
    main()
