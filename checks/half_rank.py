#!/usr/bin/env python3
"""Verify all 375 exact enclosures of the three-action lemma.

Python 3.10+ and NumPy. Run with ordinary Python (without -O).
Default: read cells.jsonl.gz alongside this file. All acceptance tests use
integers and fractions. Only diagnostic decimals use floating point.
--regenerate proposes the inputs numerically and checks them from scratch.
--export PATH also saves regenerated proposals to a new gzip JSON Lines file.
"""

import argparse
import gzip
import io
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

from fractions import Fraction as F
import numpy as np

if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")

Q = 1 << 52                  # integer scale
R = 1 << 25                  # physical radius R/Q = 2^-27
CE = 32                     # uniform cost error CE/Q
N = 5                       # order of the two square-root approximants
ROOTS = (20, 2, 10)         # order of the three inverse square roots
SHAPES = {"roots": (3,), "L": (N+1, 2), "z": (N+2, 56),
          "M": (56, 56), "T": (6, 8, 8)}
I = np.eye(8, dtype=int)
Z = np.diag([1, -1])
X = np.array([[0, 1], [1, 0]])
p = np.kron([1, 1, -1, -1], [1, -1])
P = np.outer(p, p)           # elementwise mask for the parity conjugation
upper = np.triu(np.ones((8, 8), dtype=bool))
idx = np.stack([upper & (P == 1), upper])
assert idx.sum() == 56


def toint(x):
    return np.vectorize(lambda a: round(a*Q), otypes=[object])(x)


def norm(x):
    return abs(x).sum(-1).max()


def symmetric(z):
    h = np.zeros(z.shape[:-1] + (2, 8, 8), dtype=z.dtype)
    h[..., idx] = z
    return h + h.swapaxes(-1, -2) * (1-I)


def unpack(z, C, scale):
    # Caller supplies the scale of the constant identity. Set to 0 for dF.
    y, e = symmetric(z).swapaxes(0, 1)
    s = y[:, None, :, :] - C
    u = np.stack([-(1+P)*e, e], 1)
    u[0, 0] += I.astype(z.dtype) * scale
    return s, u


dS, dU = unpack(np.eye(56, dtype=int), np.zeros((2, 8, 8), dtype=int), 0)


def symm(q):
    return (q + q.swapaxes(-1, -2))[..., idx]


def func(s, u):
    return symm(s @ u)


def jac(s, u):
    return symm(dS @ u + s @ dU).T


def frame(y, d, z, x, roots):
    # Frame terms for a=(x,y,y,x,z), b=(-d,-x,x,d,0).
    k = F(5, 4)
    r1, r2, r3 = [F(r, Q) for r in roots]
    for v, j in zip((r1, r2, r3), ROOTS):
        assert v > 0 and abs(v*v - F(1, j)) <= F(1, Q)
    u = (x-y)*r1
    a = np.array([[(x+y)/2, u, 0, 0], [u, (x+y+8*z)/10, 0, 0],
                  [0, 0, x, 0], [0, 0, 0, y]], dtype=object)*k
    b = np.array([[0, 0, -d*r2, x*r2], [0, 0, -d*r3, -x*r3],
                  [-d*r2, -d*r3, 0, 0], [x*r2, -x*r3, 0, 0]], dtype=object)*k
    return np.kron(np.array([a, b]), np.eye(2, dtype=int))


def norms(y, d):
    x, z, k = F(-1), F(34, 100), F(5, 4)
    return np.array([k*(2*x*x+2*y*y+z*z-(2*x+2*y+z)**2/5),
                     2*k*(1+d*d)], dtype=object)


def parameters(j):
    # t+h*s for -1 <= s <= 1.  The two choices both work at t=0.046.
    h = F(1, 10000)
    t = (2*j+1)*h
    if j < 230:
        y, d, v, w = F(84, 100), F(13, 100), F(0), F(0)
    else:
        y, d, v, w = F(521, 1000)+6*t, F(46, 1000)+t, 6*h, h
    p = np.zeros((2*N+1, 2), dtype=object)
    p[0] = norms(y, d)
    p[1] = (norms(y+v, d+w) - norms(y-v, d-w))/2
    p[2] = norms(y+v, d+w) - p[0] - p[1]
    return t, h, y, d, v, w, p


def util(j, roots, L):
    t, h, y, d, v, w, p = parameters(j)
    C = np.zeros((N+2, 2, 8, 8), dtype=object)
    C[0] = frame(y, d, F(34, 100), F(-1), roots)
    C[1] = frame(v, w, F(0), F(0), roots)
    # Verify both positive spin lengths and their squared residuals.
    assert (L[0]-abs(L[1:]).sum(0) > Q).all()
    for k in range(2):
        a = np.convolve(L[:, k], L[:, k])
        assert sum(abs(a-p[:, k]*(Q**2))) <= 32*Q
    for i, l in enumerate(L):
        mat = np.kron(np.eye(4, dtype=int),
                      [l[0]*Z.astype(object), l[1]*X.astype(object)])
        C[i] -= mat*(t/Q)
        C[i+1] -= mat*(h/Q)
    # The only remaining rounding is to nearest Q^{-1} in each coefficient.
    assert all(type(a) in (int, F) for a in C.flat)
    return toint(C)


def initial(w):
    # Alternating projections with a scaled dual variable, as a warm start.
    v = w - w.mean(0)
    costs = v*4/np.linalg.norm(v)
    E = I/3 + np.zeros_like(costs)
    U = np.zeros_like(costs)
    for _ in range(250):
        A = E + U + costs
        A = A + (I-A.sum(0))/3
        s, x = np.linalg.eigh(A-U)
        En = (x*s.clip(0)[:, None, :]) @ x.transpose(0, 2, 1)
        U += En - A
        err = np.linalg.norm(En-E) + np.linalg.norm(A-En)
        E = En
        if err < 1e-7:
            break
    y = (w @ E).sum(0)
    return np.array([(y+y.T)/2, E[1]])[idx]


def propose(C):
    # Numerical proposals only. The proof never assumes convergence here.
    a, b = C[0]
    z = np.zeros((len(C), 56))
    z[0] = initial(np.stack([a, b, -b]))
    for _ in range(9):
        s, u = unpack(z, C, 1)
        J = jac(s[0], u[0])
        r = func(s[0], u[0])
        if abs(r).max() < 4e-16:
            break
        z[0] -= np.linalg.solve(J, r)
    M = np.linalg.inv(J)
    for i in range(1, len(C)):
        s, u = unpack(z, C, 1)
        z[i] = -M @ sum(func(s[k], u[i-k]) for k in range(1, i+1))
    return toint(z), toint(M)


def tests(C, s, u):
    # Fixed order of the six column frames in each record's T array.
    return (s[:, 0]+u[:, 0], s[:, 1]+u[:, 1], s[:, 0]-u[:, 0],
            s[:, 1]-u[:, 1], C[:, 0]-C[:, 1], C[:, 1])


def regenerate(j):
    roots = [round(np.sqrt(1/k)*Q) for k in ROOTS]
    p = parameters(j)[-1]
    b = [np.sqrt(p[0].astype(float))]
    for i in range(1, N+1):
        b.append((p[i].astype(float)-sum(b[r]*b[i-r] for r in range(1, i)))/(2*b[0]))
    L = toint(np.array(b))
    C = util(j, roots, L)
    z, M = propose(C.astype(float)/Q)
    s, u = unpack(z, C, Q)
    T = [toint(np.linalg.eigh(H[0].astype(float))[1]).tolist() for H in tests(C, s, u)]
    return dict(j=j, Q=Q, roots=roots, L=L.tolist(), z=z.tolist(), M=M.tolist(), T=T)


def inertia(H, T, expected, floor):
    # Positive and negative test spaces are certified separately. No
    # orthogonality or rank assumption about the proposal T is needed.
    A = T.T @ H[0] @ T
    dev = norm(abs(H[1:]).sum(0)) + 8*(3*R+2*CE)
    m = 2*abs(A.diagonal()) - abs(A).sum(1) - dev*abs(T.T @ T).sum(1)
    assert type(m.min()) == int and 10000*m.min() > floor*Q**3
    if expected is not None:
        assert (A.diagonal() > 0).sum() == expected
    return F(m.min(), Q**3)


def check(j, record):
    assert type(record) is dict and record.keys() == SHAPES.keys() | {"j", "Q"}
    assert type(record["j"]) is int and record["j"] == j and 0 <= j < 375
    assert type(record["Q"]) is int and record["Q"] == Q
    arrays = {}
    for key, shape in SHAPES.items():
        a = np.asarray(record[key], dtype=object)
        assert a.shape == shape and all(type(x) is int for x in a.flat), (j, key)
        arrays[key] = a
    C = util(j, arrays["roots"], arrays["L"])
    z, M, T = arrays["z"], arrays["M"], arrays["T"]
    s, u = unpack(z, C, Q)
    assert abs(u).sum(0).max() <= 2*Q
    J = [jac(a, b) for a, b in zip(s, u)]
    assert type(J[0][0, 0]) == int and type(M[0, 0]) == int
    H = [M @ a for a in J]
    H[0] -= np.eye(56, dtype=object)*Q**2
    D = norm(sum(abs(x) for x in H))
    rr = [sum(func(s[k], u[i-k])
              for k in range(max(0, i-len(C)+1), min(i+1, len(C))))
          for i in range(2*len(C)-1)]
    eta = abs(np.array(rr) @ M.T).sum(0).max() + norm(M)*32*CE*Q
    Z0 = D + norm(M)*(32*CE+64*R)
    assert type(D) == type(eta) == type(Z0) == int
    assert Z0 < Q**2 and eta < R*(Q**2-Z0)
    # Outward bounds in the table. The decimal output below is diagnostic.
    if j < 230:
        nb, eb, zb, fp, fn, fd = 133, 41, 473, 1160, 1150, 200
    else:
        nb, eb, zb, fp, fn, fd = 418, 130, 633, 680, 670, 65
    assert norm(M) < nb*Q
    assert 10000*eta < eb*R*Q**2 and 1000*Z0 < zb*Q**2
    W = tests(C, s, u)
    mp = min(inertia(W[k], T[k], 8, fp) for k in (0, 1))
    mn = min(inertia(W[k], T[k], 4, fn) for k in (2, 3))
    md = min(inertia(W[k], T[k], None, fd) for k in (4, 5))
    return [F(norm(M), Q), F(eta, R*Q**2), F(Z0, Q**2), mp, mn, md]


def unique_keys(pairs):
    obj = dict(pairs)
    assert len(obj) == len(pairs), "Duplicate JSON key"
    return obj


def reject_number(token):
    raise ValueError("Only JSON integers are allowed")


def read_record(source, j):
    line = source.readline(1 << 18)
    assert line.endswith(b"\n"), f"Missing, truncated or oversized cell {j}"
    return json.loads(line.decode("ascii"), object_pairs_hook=unique_keys,
                      parse_float=reject_number, parse_constant=reject_number)


def verify(source=None, output=None):
    for start, end in [(0, 230), (230, 375)]:
        rows = []
        for j in range(start, end):
            record = regenerate(j) if source is None else read_record(source, j)
            rows.append(check(j, record))
            if output is not None:
                output.write(json.dumps(record, separators=(",", ":")).encode("ascii") + b"\n")
            if (j+1) % 25 == 0:
                print("Verified cells through", j+1, flush=True)
        extrema = [(max if k < 3 else min)(col)
                   for k, col in enumerate(zip(*rows))]
        print("Cells", start, "to", end-1, "passed.")
        print("max ||M||, eta/r, Z, min m+, m-, md (diagnostic decimals)")
        print(" ".join("%.8g" % float(e) for e in extrema), flush=True)
    if source is not None:
        assert source.read(1) == b"", "Data after cell 374"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate", action="store_true", help="recompute all proposals")
    parser.add_argument("--export", type=Path, metavar="PATH",
                        help="regenerate, verify and save to a new gzip file")
    args = parser.parse_args()
    if args.export is not None:
        if args.export.exists():
            parser.error("refusing to overwrite an existing file")
        # Publish only after every cell passes. Omit filename and timestamp.
        buffer = io.BytesIO()
        with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as output:
            verify(output=output)
        with args.export.open("xb") as f:
            f.write(buffer.getbuffer())
    elif args.regenerate:
        verify()
    else:
        with gzip.open(Path(__file__).with_name("cells.jsonl.gz"), "rb") as source:
            verify(source=source)
    print("All 375 cells certified.")


if __name__ == "__main__":
    main()
