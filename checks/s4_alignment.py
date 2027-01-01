"""Reproduce Table S4, including a search over the common multiplicity factor.

Run from any directory with 'python3 -B path/to/checks/s4_alignment.py'.
This script uses the archived binary64 inputs, not a platform's QR conventions.
It imports the rank-constrained diagnostics and the unrestricted Bayes solver
from the companion in this directory. No optimization package is needed.
All estimates here are numerical, with no directed rounding.
"""
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from leakage import bayes, blocks, compare, effects, op, positive_power
from variation import I, X, Y, Z, adj, check, combine, dot, kron, optimum, paired

if not __debug__:
    raise RuntimeError("Run without -O to enable all checks.")

# Each row gives delta_I/tau, sqrt(e_sym)/tau, and min_D delta_D/tau.
TABLE = np.array([
    [[9.91484, .17185, 5.10187], [9.89824, .17181, 5.10157],
     [9.89661, .17181, 5.10155], [9.89645, .17181, 5.10155]],
    [[4.02068, .10981, 3.03636], [4.01925, .10979, 3.03446],
     [4.01911, .10979, 3.03427], [4.01909, .10979, 3.03425]],
])
BASIS = np.array([I(2), 1j*X, 1j*Z])


def inputs():
    # Freeze both orthogonal completion and channel, including all QR signs.
    data = json.loads(Path(__file__).with_name("s4_inputs.json").read_text())
    q = np.array(data["q"])
    u = np.array(data["U_real"]) + 1j*np.array(data["U_imag"])
    w = np.array([-1., .84, .84, -1., .34])
    v = np.array([-.13, 1., -1., .13, 0.])
    check(q.T @ q, I(5))
    check(adj(u) @ u, I(16))
    check(np.tril(q.T @ np.column_stack([np.ones(5), w, v]), -1))
    h = np.sqrt(5/4)*q[:, 1:]
    check(h @ h.T, 1.25*I(5)-.25)
    # Spin matrices in the native tensor order of the article's S4.
    gam = np.array([kron(Z, I(2)), kron(X, I(2)), kron(Y, X), kron(Y, Z)])
    rho = np.array([(2*I(16) - kron(np.outer(b, b), I(4))
                     + .035*kron(I(4), np.tensordot(b, gam, axes=1)))/28
                    for b in h])
    check(rho, paired(rho))
    check(rho.sum(0), 5*I(16)/16)
    rows = np.array([w-(8/35)*w.sum(), v, -v])
    utility = -28*combine(rows, rho)
    a = utility[:, ::2, ::2].real
    check(utility, kron(a, I(2)))
    anchor, _, _ = optimum(a)
    check(anchor.imag)
    b = rows-rows.min(0)
    risks = (b*dot(effects(anchor), rho)).sum(0)
    assert min(risks) > 0
    loss = b/risks
    loss /= loss.max()
    check(np.ptp((loss*dot(effects(anchor), rho)).sum(0)))
    out = u @ rho @ adj(u)
    mean = (out + paired(u) @ rho @ adj(paired(u)))/2
    check(mean, paired(mean))
    return rho, anchor, loss, risks/risks.sum(), (out, mean)


def search(B, tol=1e-9):
    """Minimize ||sum d_j B_j||_op on real unit vectors d in R^3.

    Up to sign every unit direction points to a positive face of [-1,1]^3.
    At a center choose leading singular vectors l,r. The real functional
    g_j = Re(l^* B_j r) supports the norm. Every radial direction is a
    positive linear combination of unit corner directions with coefficient
    sum >= 1. Thus a nonnegative corner minimum of g.d bounds the cell
    from below. A negative corner minimum leaves the trivial bound 0.
    Tolerance controls the subdivision only, not floating-point errors.
    """
    def radial(z):
        return z/np.linalg.norm(z, axis=-1, keepdims=True)

    axes = np.array([np.delete(I(3), i, 0) for i in range(3)])
    signs = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    centers = I(3)
    face = np.arange(3)
    half = 1.
    best = np.inf
    total = 0
    for _ in range(32):
        n = radial(centers)
        a = np.einsum("ai,ijk->ajk", n, B)
        left, s, vh = np.linalg.svd(a, full_matrices=False)
        j = s[:, 0].argmin()
        if s[j, 0] < best:
            best = s[j, 0]
            d = n[j]
        g = np.einsum("ai,kij,aj->ak", left[:, :, 0].conj(), B,
                      vh[:, 0, :].conj()).real
        check((g*n).sum(1), s[:, 0])
        offsets = np.einsum("ci,aij->acj", signs, axes[face])*half
        corners = radial(centers[:, None, :]+offsets)
        lower = np.einsum("aci,ai->ac", corners, g).min(1).clip(min=0)
        total += len(centers)
        keep = lower < best-tol
        if not keep.any():
            return best, d, total
        half /= 2
        centers = (centers[keep, None, :]+offsets[keep]/2).reshape(-1, 3)
        face = np.repeat(face[keep], 4)
    raise ArithmeticError("Subdivision budget exhausted")


def diagnostics(anchor, v, tau, slack):
    # Check Procrustes alignment from the effects, without using their
    # eigenvectors or the SVD row factors from the original solver.
    f, a = effects(v), blocks(anchor)
    reconstructed = positive_power(a @ f @ adj(a), -.5) @ a @ f
    check(reconstructed, blocks(v), tol=1e-11)
    eig, q = np.linalg.eigh(slack)
    root = (q[:, :, 8:]*np.sqrt(eig[:, None, 8:])) @ adj(q[:, :, 8:])
    check(root @ root, slack)
    delta, excess, seed = compare(v, root)
    assert excess < 1e-10
    P = I(24)-v @ adj(v)
    B = np.array([P @ kron(I(12), D) @ v.conj()/tau for D in BASIS])
    check(op(B[0]), delta/tau, tol=1e-8)
    best, d, cells = search(B)
    D = sum(dj*Dj for dj, Dj in zip(d, BASIS))
    check(D, D.T)
    check(D @ D.conj(), I(2))
    assert best <= min(map(op, B))+1e-8
    # Independent reading of the chosen conjugation via the principal
    # angles between the perturbed range and its conjugate.
    complement = np.linalg.qr(v, mode="complete")[0][:, 16:]
    check(op(adj(complement) @ kron(I(12), D) @ v.conj())/tau,
          best, tol=1e-8)
    return np.array([delta/tau, seed/tau, best]), d, cells


def main():
    rho0, anchor, loss, prior, moved = inputs()

    def solve(rho, x):
        return bayes(rho, loss, prior+np.r_[x, -x.sum()], anchor)

    step = 1e-6
    jac = np.stack([(solve(rho0, e)[0]-solve(rho0, -e)[0])/(2*step)
                    for e in step*I(4)], axis=1)
    print("channel tau delta_I/tau sqrt(e_sym)/tau min_D(delta_D)/tau"
          " d0 d1 d2 cells max_risk_residual")
    for h, target in enumerate(moved):
        for j, tau in enumerate((1e-3, 1e-4, 1e-5, 1e-6)):
            rho = (1-tau)*rho0+tau*target
            x = np.zeros(4)
            for _ in range(14):
                error, v, slack = solve(rho, x)
                if np.linalg.norm(error) < 1e-12:
                    break
                x -= np.linalg.solve(jac, error)
            check(error, tol=1e-12)
            values, d, cells = diagnostics(anchor, v, tau, slack)
            check(values, TABLE[h, j], tol=7e-6)
            print(f"Psi_{h+1} {tau:.0e}", *(f"{a:.9f}" for a in (*values, *d)),
                  cells, f"{max(abs(error)):.3g}", flush=True)
    print("All eight numerical comparisons passed.")


if __name__ == "__main__":
    main()
