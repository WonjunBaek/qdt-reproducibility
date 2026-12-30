"""Finite floating-point checks of the apparatus constructions in the article.

Run with Python 3, NumPy and the adjacent hierarchy.py, with assertions enabled.
The analytic arguments establish universality, minimal dimensions and depths.
These regressions test representative matrices, not all possible devices.
"""
from itertools import combinations

import numpy as np

from hierarchy import generators


def dag(a):
    return a.conj().swapaxes(-2, -1)


def check(a, b):
    error = np.max(np.abs(a - b))
    assert error < 3e-10, error
    return error


def roots(a):
    """Return the square root, support inverse square root and kernel projector."""
    check(a, dag(a))
    d, u = np.linalg.eigh(a)
    assert d.min() > -1e-11
    mask = d > 1e-11
    v = u[:, mask]
    pos = np.sqrt(d[mask])
    return (v * pos) @ dag(v), (v / pos) @ dag(v), np.eye(len(a)) - v @ dag(v)


def check_povm(m):
    check(m, dag(m))
    check(sum(m), np.eye(m.shape[1]))
    assert np.linalg.eigvalsh(m).min() > -3e-10


def ic_example(r):
    """An independent rank-one family normalized by a common congruence."""
    e = np.eye(r, dtype=complex)
    a = np.vstack(list(e) + [e[i] + z * e[j]
                              for i, j in combinations(range(r), 2)
                              for z in (1, -1j)])
    _, inv, _ = roots(dag(a) @ a)
    v = a @ inv
    m = np.einsum("ai,aj->aij", v.conj(), v)
    check_povm(m)
    assert np.linalg.matrix_rank(m.reshape(r*r, r*r)) == r*r
    return v, m


def real_compression(r):
    v, m = ic_example(r)
    # Set each row phase so the first column is real. The real span of
    # the real and imaginary parts then needs at most 2r-1 coordinates.
    v = np.exp(-1j * np.angle(v[:, 0]))[:, None] * v
    check(v[:, 0].imag, 0)
    real_columns = np.hstack([v.real, v[:, 1:].imag])
    assert np.linalg.matrix_rank(real_columns) == 2*r - 1
    u = np.linalg.qr(real_columns, mode="reduced")[0]
    embedding = u.T @ v
    detector = np.einsum("ai,aj->aij", u, u)
    check_povm(detector)
    check(dag(embedding) @ embedding, np.eye(r))
    err = check(dag(embedding) @ detector @ embedding, m)
    print(f"IC r={r}, real detector dimension={len(embedding)}, error={err:.3g}")


def balanced_tree(m):
    """Reconstruct all leaf effects using local binary Lüders steps."""
    check_povm(m)
    if len(m) == 1:
        return np.eye(m.shape[1])[None, :, :], 0, 0
    left, right = np.split(m, [len(m)//2])
    check(sum(left) + sum(right), np.eye(m.shape[1]))
    leaves = []
    depth = singular = 0
    for group in (left, right):
        half, inv, kernel = roots(sum(group))
        conditional = inv @ group @ inv
        conditional[0] += kernel
        inner, d, count = balanced_tree(conditional)
        leaves.append(half @ inner @ half)
        depth = max(depth, 1 + d)
        singular += count + int(kernel.trace().real > 0.5)
    return np.concatenate(leaves), depth, singular


def test_trees():
    _, m = ic_example(3)
    # A separate test includes a zero branch as well as singular branches.
    extra = np.concatenate([np.zeros_like(m[:2]), m])
    for target in (m, extra):
        out, depth, singular = balanced_tree(target)
        assert depth == (len(target)-1).bit_length() and singular > 0
        err = check(out, target)
        print(f"Tree k={len(target)}, depth={depth}, singular={singular}, error={err:.3g}")


def max_tv(a, b):
    """Exhaust all events. Maximizing over states gives an operator norm."""
    delta = a - b
    check(sum(delta), 0)
    # An event and its complement have the same norm, so omit the last label.
    events = np.array([[(j >> i) & 1 for i in range(len(a)-1)]
                       for j in range(1 << (len(a)-1))])
    diffs = np.einsum("sa,aij->sij", events, delta[:-1])
    return np.max(np.abs(np.linalg.eigvalsh(diffs)))


def compatibility():
    """Test block conjugation, its compatible limit and intermediate leakage."""
    r = 3
    _, m = ic_example(r)
    eye = np.eye(r)
    swap = np.kron([[0, 1], [1, 0]], eye)
    detector = np.zeros((len(m), 2*r, 2*r), dtype=complex)
    detector[:, :r, :r] = m
    detector[:, r:, r:] = m.conj()
    check_povm(detector)
    check(swap @ detector.conj() @ swap, detector)
    check(detector[:, :r, :r], m)
    u = np.fft.fft(eye, norm="ortho") @ np.diag(np.exp(1j*np.arange(r)))
    j = u @ u.T
    check(j @ j.conj(), eye)
    for theta in (np.full(r, np.pi/4), np.pi/4 - 1e-5*np.arange(1, r+1),
                  np.array([0.2, 0.4, 0.6]), np.zeros(r)):
        v = np.vstack([np.diag(np.cos(theta)), np.diag(np.sin(theta))]) @ dag(u)
        check(dag(v) @ v, eye)
        cv = swap @ v.conj()
        leak = np.linalg.norm((np.eye(2*r) - v @ dag(v)) @ cv, ord=2)
        check(leak, np.max(np.abs(np.cos(2*theta))))
        check(dag(v) @ cv @ j.conj(), u @ np.diag(np.sin(2*theta)) @ dag(u))
        effective = dag(v) @ detector @ v
        seed = (effective + j @ effective.conj() @ dag(j))/2
        check_povm(seed)
        check(j @ seed.conj() @ dag(j), seed)
        distance = max_tv(effective, seed)
        assert distance <= leak/2 + 1e-11
        if leak < 1e-12:
            check(effective, seed)
        if leak > 1 - 1e-12:
            check(effective, u @ m @ dag(u))
            assert distance > 0.01
        print(f"Compatibility leakage={leak:.6g}, worst-case TV to seed={distance:.6g}")


def one_reset(n, b):
    """Condition on rejecting the first action. The rest form a PVM."""
    k, d = n+1, 1 << (n//2)
    r = n*d
    frame = np.linalg.qr((np.eye(k)-1/k)[:, :n])[0].T
    g = np.array(list(generators(n))).reshape(r, d)/np.sqrt(n)
    c = np.sqrt(1-b*b)
    blocks = []
    for w in frame.T:
        p = np.kron(w[:, None], np.eye(d))
        blocks.append(p + (c-1)*g @ (dag(g) @ p) - b*g/np.sqrt(k))
    s = np.eye(r) - blocks[0] @ dag(blocks[0])
    eig, u = np.linalg.eigh(s)
    check(eig.min(), (1-2*b*c)/k)
    assert eig.min() > 0
    rest = np.hstack(blocks[1:])
    t = u @ ((dag(u) @ rest)/np.sqrt(eig[:, None]))
    # A square unitary stack has mutually orthogonal projection blocks.
    orth = check(dag(t) @ t, np.eye(r))
    error = check(u @ (np.sqrt(eig[:, None])*(dag(u) @ t)), rest)
    print(f"One reset k={k}, b={b}, orthogonality={orth:.3g}, error={error:.3g}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    for dimension in (2, 3, 4):
        real_compression(dimension)
    test_trees()
    compatibility()
    for n in (4, 12):
        for b in (0.1, 0.02):
            one_reset(n, b)
