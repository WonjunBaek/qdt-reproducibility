"""Checks for the optional construction for all k>=3.

Verify scalar identities symbolically, then test the first variation using
actual Clifford matrices. Neither the IFT nor the all-k existence statement
is inferred from finite numerical tests.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import sympy as sp

if not __debug__:
    raise RuntimeError("Run with Python assertions enabled.")


def scalar_checks():
    k = sp.symbols('k', integer=True, positive=True)
    a = (k-1)/k
    g = a/(k-2)
    assert sp.cancel(1 - k*g + g/a) == 0
    assert sp.expand(a*a-1/k**2-(1-2/k)) == 0
    assert sp.cancel((1-2/k)+k/k**2-a) == 0
    assert sp.cancel(-2*a*g*(2*a-a)+2*a*a*g) == 0
    print('Exact scalar identities passed.')


def clifford(p):
    eye, x, y, z = np.eye(2), np.array([[0,1],[1,0]]), np.array([[0,-1j],[1j,0]]), np.diag([1,-1])
    gamma = []
    for a in range(p//2):
        for v in (x,y):
            h = np.eye(1)
            for j in range(p//2):
                h = np.kron(h,z if j < a else v if j == a else eye)
            gamma.append(h)
    return np.array(gamma)


def numerical(n,q,p):
    k=n+1
    assert q*(n-1)<p<=q*n and p%8==4
    D=2**(p//2)
    d=q*D
    r=n*d
    I=np.eye
    norm=np.linalg.norm
    gen=clifford(p)
    T=np.kron(I(q),np.linalg.multi_dot(list(gen[1::2])))
    assert norm(T@T.conj()+I(d))<1e-10
    c=4*(np.arange(q)-(q-1)/2)
    A=np.diag(np.ones(q-1),1)+np.diag(np.ones(q-1),-1)
    def V(z):
        W=np.kron(z[0]*np.diag(c)+z[1]*A,I(D)).astype(complex)
        for j in range(p):
            loc=slice(j//n*D,(j//n+1)*D)
            W[loc,loc]+=z[j%n]*gen[j]
        return W
    simplex=np.linalg.qr(np.ones((k,1)),mode='complete')[0][:,1:]
    P=[np.kron(z[:,None],I(d)) for z in simplex]
    v=[V(z) for z in simplex]
    a=n/k
    g=a/(k-2)
    B=sum(Pi@Vi for Pi,Vi in zip(P,v))
    R=sum(Pi@Vi@Pi.T for Pi,Vi in zip(P,v))
    H=k*g*R
    err=[norm(sum(v)),norm(sum(P)),norm(sum(Pi@Pi.T for Pi in P)-I(r))]
    total=np.zeros((r,r),complex)
    for Pi,Vi in zip(P,v):
        E=Pi@Pi.T
        Q=I(r)-E/a
        Z=-g*(B@Pi.T+Pi@B.conj().T)
        total+=Z
        W=Q@Z+(np.kron(I(n),Vi)-H)@E
        deriv=E@Z+Z@E-a*Z
        err.extend([abs(np.trace(Vi)), norm(T@Vi.conj()@T.conj().T-Vi),
                    norm(Pi.T@B-Vi),norm(R@Pi-Pi@Vi+B/k),
                    norm(W+W.conj().T),norm(Pi.T@deriv@Pi+2*g*a*a*Vi),
                    abs(np.trace((I(r)+Q)@Z))])
    err.append(norm(total))
    assert max(err)<1e-9
    print(f'k={k} q={q} p={p} r={r} max residual={max(err):.3e}')


if __name__=="__main__":
    scalar_checks()
    for params in ((2,2,4),(4,1,4),(6,2,12)):
        numerical(*params)
    print('All first-variation checks passed.')
