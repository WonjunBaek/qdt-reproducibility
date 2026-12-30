"""Exact lower bound for the fixed eight-dimensional tuple in Appendix B 4.

The Gram matrix is formed in elementary symmetric coordinates, including
weight two for off-diagonal coordinate pairs. The check concerns the fixed
tuple, not either of the finite-noise channels of Table S4.
"""
import numpy as np

if not __debug__:
    raise RuntimeError("Enable assertions.")

I = np.eye(8, dtype=object)
P = np.diag(np.repeat(np.arange(1, 5), 2)).astype(object)
A = np.zeros((8, 8), dtype=object)
B = A.copy()
for k in (2, 4, 6):
    A[:2, k:k+2] = I[:2, :2]
A = A + A.T
B[2:4, 4:6] = [[0, 1], [1, 0]]
B[2:4, 6:8] = [[1, 0], [0, -1]]
B = B - B.T
# P and A+iB are the two perturbations before scaling by 1/96.
blocks = [(P, 0*I), (A, B), (-P-A, -B)]
assert all((a == a.T).all() and (b == -b.T).all() for a,b in blocks)
assert all((abs(a)+abs(b)).sum(axis=1).max() < 32 for a,b in blocks)
columns = []
for i in range(8):
    for j in range(i,8):
        z = 0*I
        z[i,j] = z[j,i] = 1
        columns.append(z)
Z = np.stack(columns)
weights = np.diag((Z*Z).sum(axis=(1,2)))
assert weights.trace() == 64
# 96 times the intertwiner maps for all three blocks.
R, T = [np.concatenate([w.reshape(36,-1) for w in parts],axis=1)
        for parts in ([a@Z-Z@a for a,b in blocks],
                      [b@Z+Z@b for a,b in blocks])]
real = 16*(R@R.T+T@T.T)-9*weights
imag = 16*(R@T.T-T@R.T)
H = np.block([[real,-imag],[imag,real]])
assert H.shape == (72,72)
assert all(type(n) is int for n in H.flat) and (H == H.T).all()
# Bareiss pivots are successive leading principal minors of the real form.
last = 1
for j in range(72):
    pivot = H[0,0]
    assert type(pivot) is int and pivot > 0
    if j < 71:
        tmp = pivot*H[1:,1:] - H[1:,:1]@H[:1,1:]
        assert (tmp % last == 0).all()
        H = tmp // last
    last = pivot
assert 9*128**2 == 16*96**2
print("Eight-dimensional reference tuple: 72 positive leading minors, mu_sharp > 1/128.")

