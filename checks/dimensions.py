"""Exact matrix checks for Sections V, VI E and VIII.

A common invertible congruence preserves supported injectivity, so the
rank test can use unnormalized embeddings. No random inputs are used.
"""
import sympy as sp

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")

I = sp.I
e = sp.eye(2)
X = sp.Matrix([[0, 1], [1, 0]])
Y = sp.Matrix([[0, -I], [I, 0]])
Z = sp.diag(1, -1)
kron = sp.kronecker_product
U = kron((e-I*X)/sp.sqrt(2), Y)
assert U*U.H == sp.eye(4)
g = [kron(X, e), kron(Z, e), kron(Y, X), kron(Y, Z)]
T = kron(e, Y)
assert T*T.conjugate() == -sp.eye(4)
for a, b in zip([kron(X, e), kron(Z, X), kron(Z, Z), kron(Y, e)],
                [g[0], g[2], g[3], g[1]]):
    assert (U*a*U.H-b).expand() == sp.zeros(4)
    assert T*b.conjugate()*T.H == b
assert sp.Matrix.vstack(*(kron(a, sp.eye(4))-kron(sp.eye(4), a.T)
                          for a in g)).rank() == 15
assert (g[0]*g[1]+g[1]*g[0]).is_zero_matrix
print('Four Clifford generators: unitary conversion and scalar commutant verified.')

W = sp.Matrix([[0, 1, I], [1, 0, 1], [-I, 1, 0]])
F1 = sp.diag(1, 2, 3)/16
F2 = (4*sp.eye(3)+W)/16
F3 = sp.eye(3)-F1-F2
for A in [F1, F2, F3]:
    assert A == A.H
    assert all(A[:d, :d].det() > 0 for d in [1, 2, 3])
assert W[0, 1]*W[1, 2]*W[2, 0] == -I
u = sp.eye(6)[:, :3]
v = sp.eye(6)[:, 3:]
assert sp.Matrix.hstack(*(kron(A, A.conjugate()) for A in [u, v, u+v])).rank() == 27
assert (v.row_join(u+v)).rank() == 6
print('Three actions in dimension six: positivity, cycle product and support rank 27 verified.')

tetra = [(e+(a*X+b*Y+c*Z)/sp.sqrt(3))/4 for a, b, c in
         [(1,1,1), (1,-1,-1), (-1,1,-1), (-1,-1,1)]]
assert sum(tetra, sp.zeros(2)).expand() == e
for A in tetra:
    assert A == A.H and A.trace() == sp.Rational(1,2)
    assert A.det().simplify() == 0
gram = sp.Matrix(4, 4, lambda i,j: (tetra[i]*tetra[j]).trace().expand())
assert gram == sp.eye(4)/6 + sp.ones(4)/12
assert gram.rank() == 4
print('Tetrahedron: rank-one effects, completeness and linear independence verified.')
