"""Floating-point checks of the perturbed trine construction. Python 3 + NumPy.
The small example checks ranks by SVD. At n=12 a Frobenius norm bound uses
only the signal Gram matrix and the perturbed block, never the full Choi matrix.
These are finite illustrations, not certificates of strict separation.
"""
import numpy as np

X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
kron = np.kron
norm = np.linalg.norm

def adj(a):
    return a.conj().swapaxes(-1, -2)

def close(a, b):
    assert np.max(np.abs(a-b)) < 5e-10

def invroot(a):
    s, u = np.linalg.eigh(a)
    assert s.min() > 0
    return (u/s**.5) @ adj(u)

def trine(q, alpha):
    """Compress the three coordinate projections in a continuous paired frame."""
    m = 2*q
    I = np.eye(m)
    D = kron(np.diag(np.arange(q)-(q-1)/2), np.eye(2))
    W = np.zeros((m, m), complex)
    for j in range(1, q):
        W[:2, 2*j:2*j+2] = np.eye(2)
    W[2:4, 4:6], W[2:4, 6:8] = 1j*X, 1j*Z
    W = W + adj(W)
    F = I/3 + alpha*np.array([D, W, -D-W])
    U = np.array([[2, 0], [-1, np.sqrt(3)], [-1, -np.sqrt(3)]])/np.sqrt(6)
    V0 = np.array([kron(u, I) for u in U])
    V = np.array([invroot(f) @ v for f, v in zip(F, V0)])
    V = V @ invroot(sum(adj(V) @ V))
    E = adj(V) @ V
    P = adj(V) @ np.linalg.solve(I-F, V)
    close(V @ adj(V), I-F)
    close(sum(E), np.eye(2*m))
    close(np.trace(E, axis1=1, axis2=2), 2*m/3)
    close(P @ P, P)
    close(P @ E, E)
    close(np.trace(P, axis1=1, axis2=2), m)
    T = kron(np.eye(2*q), Y)
    close(T @ E.conj() @ T, E)
    if q == 4:
        # Row-wise vectorization of the commutators and the supported sum.
        J = np.eye(2*m)
        comm = np.vstack([kron(e, J)-kron(J, e.T) for e in E])
        supp = np.hstack([kron(adj(v), v.T) for v in V])
        assert np.linalg.matrix_rank(comm, tol=1e-9) == (2*m)**2-1
        assert np.linalg.matrix_rank(supp, tol=1e-9) == 3*m*m
        print("q=4: scalar complex commutant and injective supported sum")
    return E, P, 1.5*(adj(V0) @ V0)

def balance(q, alpha, n=12, b=.1, eps=.01):
    """At small q use the same scalar coefficients on a smaller test block."""
    dim, r = 4*q, n*(1 << (n//2))
    E, P, P0 = trine(q, alpha)
    p, c = 1/n, np.sqrt(1-b*b)
    t = (1-p)*b/(2*(1-p)*c-(1-2*p)*(c*c-b*b))
    scale = (2-p)*r
    h = (1-eps)*t*np.sqrt(2*(1+p)/3)/scale
    # Centered generators are I-2P0. The mean anticommutes with their plane.
    I = np.eye(dim)
    B = kron(np.eye(q), X).astype(complex)
    B[:4, :4] = kron(Y, np.eye(2))
    A = kron(Y, B)
    G = I-2*P0
    close(sum(G), 0)
    close(A @ A, I)
    close(A @ G + G @ A, 0)
    a = (1-eps)*t*np.sqrt((1-2*p)/3)/scale
    mean = (2*(1-eps)/scale + eps/r)*I + a*A
    flat = E.reshape(3, -1)
    gram = (flat.conj() @ flat.T).real
    costs = mean+h*(I-2*P)
    d = np.einsum('aij,aji->a', costs, E).real
    # The scalar part of each risk agrees since tr E_i is constant and P_i E_i=E_i.
    # Remove it before subtracting the small anisotropic contributions.
    bias = a*np.einsum('ij,aji->a', A, E-2*P0/3).real
    close(d-d.mean(), bias-bias.mean())
    H = (np.linalg.solve(gram, bias.mean()-bias) @ flat).reshape(dim, dim)
    if q == 4:
        assert norm(H) > 1e-10
    close(H.trace(), 0)
    close(np.einsum('aij,aji->a', costs+H, E), d.mean())
    drift = 2*h*(P0-P)+H
    close(mean+h*G+drift, costs+H)
    delta = np.array([*drift, -sum(drift)])
    close(sum(delta), 0)
    close(np.trace(delta, axis1=1, axis2=2), 0)
    T = kron(np.eye(2*q), Y)
    close(T @ A.conj() @ T, A)
    close(T @ delta.conj() @ T, delta)
    print("q =", q, "projector change", norm(P-P0), "balancing shift", norm(H))
    if dim == (n-3)*(1 << (n//2)):
        # tr(rho_i rho_j) from the simplex overlaps and Clifford traces.
        cos = (1+p)*np.eye(n+1)-p
        signal_gram = r*(4-4*p+p*cos**2+t*t*cos)/scale**2
        inv = np.linalg.inv(signal_gram)
        close(inv @ signal_gram, np.eye(n+1))
        # Dual HS norms times output HS norms bound the Choi operator norm.
        estimate = np.sqrt(np.diag(inv)[:4]) @ norm(delta.reshape(4, -1), axis=1)
        assert 0 < estimate < eps/r
        print("n =", n, "Choi perturbation bound", estimate, "margin", eps/r)

def tangent_test():
    """Derivative and symmetric intertwiner test on four quaternionic pairs."""
    q, m = 4, 8
    step=2.**-16
    u = np.array([[2, 0], [-1, np.sqrt(3)], [-1, -np.sqrt(3)]])/np.sqrt(6)
    rows = np.array([kron(v, np.eye(m)) for v in u])
    directions = np.zeros((2,m,m),dtype=complex)
    directions[0] = kron(np.diag(np.arange(q)-(q-1)/2),np.eye(2))
    for j in range(1,q):
        directions[1,:2,2*j:2*j+2] = np.eye(2)
    directions[1,2:4,4:6],directions[1,2:4,6:8] = 1j*X,1j*Z
    directions[1] += adj(directions[1]).copy()
    G = np.array([*directions, -sum(directions)])
    def effects(s):
        blocks=np.array([invroot(np.eye(m)/3+s*g)@v for g,v in zip(G,rows)])
        blocks=blocks@invroot(sum(adj(blocks)@blocks))
        return adj(blocks)@blocks
    H = 1.5*rows@((effects(step)-effects(-step))/(2*step))@adj(rows)
    err = np.max(np.abs(H+G))
    assert err < 1e-7
    basis=[]
    for i in range(m):
        for j in range(i,m):
            w=np.zeros((m,m))
            w[i,j]=w[j,i]=1
            basis.append(w/norm(w))
    def sv(h):
        matrix=np.stack([(h@w-w@h.conj()).ravel() for w in basis],axis=1)
        return np.linalg.svd(matrix,compute_uv=False)
    s=sv(-G)
    assert len(s)==36 and s.min()>.01
    assert sv(H).min()>.01
    assert sv(np.zeros_like(G)).max()==0
    assert sv(G.real).min()<1e-10
    print("q=4: trine compression derivative error",err,
          "symmetric map rank 36/36, least singular value", s.min())


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Enable assertions")
    tangent_test()
    balance(4, .02)
    balance(144, 2.**-23)
