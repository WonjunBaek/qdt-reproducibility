"""Independent floating-point checks for the five-state decision.

Use a QR frame, solve the three-outcome problem without the parity ansatz,
and lift a normal perturbation of its complement in full dimension. This
does not call the interval verifier. No gap is inferred from rounded risks.
"""
import numpy as np

if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")

I = np.eye
kron = np.kron
X = np.array([[0., 1.], [1., 0.]])
Z = np.diag([1., -1.])
Y = 1j*X@Z
gamma = np.array([kron(Z, I(2)), kron(X, I(2)), kron(Y, X), kron(Y, Z)])


def adj(a):
    return a.conj().swapaxes(-1, -2)


def sym(a):
    return (a+adj(a))/2


def dot(x, y):
    return np.einsum("aij,bji->ab", x, y).real


def combine(rows, ops):
    return np.einsum("ah,hij->aij", rows, ops)


def check(x, y=0, tol=2e-9):
    np.testing.assert_allclose(x, y, atol=tol, rtol=0)


def paired(a):
    T = kron(I(a.shape[-1]//2), Y)
    return T@a.conj()@T


def signals(t, high):
    y, d = (.521+6*t, .046+t) if high else (.84, .13)
    w = np.array([-1, y, y, -1, .34])
    v = np.array([-d, 1, -1, d, 0])
    rows = np.array([w-(8/35)*w.sum(), v, -v])
    # Choose simplex coordinates whose first two axes are w and v.
    q = np.linalg.qr(np.stack([np.ones(5), w, v], 1), mode="complete")[0]
    u = q[:, 1:]*np.sqrt(5/4)
    check(u@u.T, 1.25*I(5)-.25)
    U = kron(u[:, :, None]*u[:, None, :], I(4))-t*kron(I(4), combine(u, gamma))
    rho = (2*I(16)-U)/28
    check(rho, paired(rho))
    check(rho.sum(0), 5*I(16)/16)
    A = -28*combine(rows, rho)
    check(A, combine([w, v, -v], U))
    a = A[:, ::2, ::2].real
    check(A, kron(a, I(2)))
    return rho, rows, a


def optimum(a):
    # Simultaneous positive-cone and affine projections for all three effects.
    C = a-a.mean(0)
    C = 3*C/np.linalg.norm(C)
    U, E = 0*C, 0*C+I(8)/3
    for _ in range(6000):
        w = E+C-U.mean(0)+(I(8)-E.sum(0))/3
        s, q = np.linalg.eigh(w)
        En = (q*s.clip(min=0)[:, None, :])@adj(q)
        U = En-w
        change = np.linalg.norm(En-E)
        E = En
        if change < 4e-14 and np.linalg.norm(E.sum(0)-I(8)) < 3e-13:
            break
    check(E.sum(0), I(8))
    S = sym((a@E).sum(0))-a
    check(S@E)
    for r in [E, S]:
        l = np.linalg.eigvalsh(r)
        check(l[:, :4])
        assert l[:, 4].min() > .02
    V = (np.sqrt(s[:, 4:])[:, :, None]*adj(q)[:, 4:, :]).reshape(12, 8)
    W = np.linalg.svd(V, full_matrices=True)[0][:, 8:]
    return kron(V, I(2)), kron(W, I(2)), kron(S/28, I(2))


def normal(F):
    rng = np.random.default_rng(136)
    g = sym(rng.normal(size=F.shape)+1j*rng.normal(size=F.shape))
    g = (g+paired(g))/2
    g -= g.mean(0)
    B = I(64).reshape(-1, 8, 8)
    D = np.concatenate([B-adj(B), 1j*(B+adj(B))])
    A = (D[:, None]@F-F@D[:, None]).reshape(len(D), -1).T
    def stacked(y):
        return np.concatenate([y.real, y.imag])
    coef = np.linalg.lstsq(stacked(A), stacked(g.ravel()), rcond=1e-10)[0]
    H = g-(A@coef).reshape(g.shape)
    H /= np.linalg.norm(H)
    check(H.sum(0))
    check(H, paired(H))
    check((A.conj().T@H.ravel()).real)
    # Symmetric-intertwiner test on F, H jointly. F alone is real.
    L = (B+adj(B))[np.triu_indices(8)[0]*8+np.triu_indices(8)[1]]
    def margin(T):
        m = T@L[:, None]-L[:, None]@T.conj()
        return np.linalg.svd(m.reshape(36, -1), compute_uv=False)[-1]
    assert margin(F) < 1e-9
    assert margin(np.concatenate([F, H])) > 1e-7
    return H


def verify(t, high):
    rho, rows, a = signals(t, high)
    V, W, S = optimum(a)
    X0 = adj(V.reshape(3, 8, 16))
    E = X0@adj(X0)
    check(E, paired(E))
    check(E.sum(0), I(16))
    check(S@E)
    prior_cost = combine(rows, rho)
    check(prior_cost-S, np.broadcast_to((prior_cost-S)[0], S.shape))
    # Equation for a zero-curvature prior. The only solution is constant.
    blocks = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        m = adj(X0[i])@rho@X0[j]
        blocks.append((rows[i]-rows[j])[:, None]*m.reshape(5, -1))
        assert np.linalg.matrix_rank(np.column_stack([X0[i], X0[j]])) == 16
    b = np.hstack(blocks)
    assert np.linalg.matrix_rank(np.hstack([b.real, b.imag]), tol=1e-9) == 4
    check(b.sum(0))
    B = rows-rows.min(0)
    risks = (B*dot(E, rho)).sum(0)
    assert min(risks) > 0
    L = B/risks
    L /= L.max()
    check(np.ptp((L*dot(E, rho)).sum(0)))
    Wb = W.reshape(3, 8, 8)
    F = adj(Wb)@Wb
    H = normal(F)
    dW = (.5*np.linalg.solve(adj(Wb), H)).reshape(24, 8)
    check(adj(W)@dW)
    dV = -W@adj(dW)@V
    dX = adj(dV.reshape(3, 8, 16))
    dE = 2*sym(dX@adj(X0))
    check(dE.sum(0))
    R = -2*sym(S@dX@np.linalg.pinv(X0))
    check(R@X0+S@dX)
    # Lift the slack motion, then cancel all conditional risk derivatives.
    C = np.vstack([np.ones(5), rows[:2]-rows[2]])
    delta = combine(np.linalg.pinv(C)[:, 1:], R[:2]-R[2])
    def change(coeff):
        return (coeff*(dot(dE, rho)+dot(E, delta))).sum(0)
    check(change(B).sum())
    T = np.array([E[0], E[1]-E[2]])
    T -= np.trace(T, axis1=1, axis2=2)[:, None, None]*I(16)/16
    dual = combine(np.linalg.inv(dot(T, T)), T)
    K = np.linalg.svd(C, full_matrices=True)[2][3:].T
    A = np.hstack([c[:, None]*K for c in rows[:2]])
    assert np.linalg.matrix_rank(A) == 4
    correction = np.linalg.lstsq(A, -change(B), rcond=1e-12)[0]
    delta += combine((correction.reshape(2, 2)@K.T).T, dual)
    check(change(L))
    check(delta, paired(delta))
    check(delta.sum(0))
    check(np.trace(delta, axis1=1, axis2=2))
    Cdot = combine(rows, delta)
    check(Cdot-R, np.broadcast_to((Cdot-R)[0], S.shape))
    # Check the tangent and a physical point close to the depolarizer.
    dualrho = combine(np.linalg.inv(dot(rho, rho)), rho)
    check(dot(rho, dualrho), I(5))
    choi = sum(kron(z.T, x) for z, x in zip(dualrho, delta))
    check(choi, adj(choi))
    choi = I(256)/16 + choi/(32*np.linalg.norm(choi))
    assert np.linalg.eigvalsh(choi).min() > .03
    for axes in [(0, 2), (1, 3)]:
        check(np.trace(choi.reshape(16, 16, 16, 16), axis1=axes[0], axis2=axes[1]), I(16))
    print("t =", t, "upper branch =", high, "ranks 8/8/8, prior rank 4,",
          "intertwiner rank 36, Choi and risk checks passed")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--centers", action="store_true",
                        help="Also check each of the 375 cell centers")
    args = parser.parse_args()
    if args.centers:
        for j in range(375):
            verify((2*j+1)/10000, j >= 230)
    for t in [.0001, .015, .035, .046]:
        verify(t, False)
    for t in [.046, .05, .065, .075]:
        verify(t, True)

