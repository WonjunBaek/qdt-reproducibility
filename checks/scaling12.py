"""Finite-noise, floating-point bracket diagnostics for the n=12 three-action loss.

This evaluates formulas for bounds on the minimax gap, not the optimum over
all real bases. No interval or asymptotic certification is performed. Only
three cyclic summands move. Their full-dimension embedding, common channel
and the bound formulas are explained in scaling12.md. Requires only NumPy.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
if not __debug__:
    raise RuntimeError("Keep assertions enabled.")

I, kron, norm = np.eye, np.kron, np.linalg.norm
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
n, D, r, b = 12, 64, 768, .1
p, c, scale = 1/n, np.sqrt(1-b*b), (2-1/n)*r
t = (1-p)*b/(2*(1-p)*c-(1-2*p)*(1-2*b*b))
h = t*np.sqrt(2*(1+p)/3)/scale
alpha = 2.**-7
v = np.array([[2., 0.], [-1., np.sqrt(3)], [-1., -np.sqrt(3)]])/2
p2 = v[:, :, None]*v[:, None, :]
P = kron(p2, I(8))
G = I(16) - 2*P
def adj(a):
    return a.conj().swapaxes(-1, -2)


def direction():
    d = kron(np.diag([-1.5, -.5, .5, 1.5]), I(2))
    w = np.zeros((8, 8), complex)
    for j in range(1, 4):
        w[:2, 2*j:2*j+2] = I(2)
    w[2:4, 4:6], w[2:4, 6:8] = 1j*X, 1j*Z
    a = [d, w+adj(w), np.zeros_like(d)]
    vp = v @ np.array([[0., 1.], [-1., 0.]])
    B = np.array([kron(np.outer(x,y)+np.outer(y,x), z)
                  for x, y, z in zip(v,vp,a)])
    assert norm(G @ B+B @ G) < 1e-12
    T = kron(I(8), Y)
    assert norm(T @ B.conj() @ T-B) < 1e-12
    assert norm(adj(B)-B) < 1e-12
    assert norm(np.trace(B, axis1=1, axis2=2)) < 1e-12
    # Three cyclic rotations of the labels realize a shared physical channel.
    Delta = np.stack([np.roll(B,-s,axis=0) for s in range(3)],axis=1)
    Delta = np.concatenate([Delta,-Delta.sum(0,keepdims=True)])
    assert norm(Delta.sum(0)) < 1e-12
    overlaps = (1+p)*I(n+1)-p
    gram = r*(4-4*p+p*overlaps**2+t*t*overlaps)/scale**2
    dualnorm = np.sqrt(np.diag(np.linalg.inv(gram)))[:4]
    opnorm = norm(Delta, ord=2, axis=(-1,-2)).max(1)
    choi = alpha*h*(dualnorm @ opnorm)
    assert choi < 1/r
    print("Choi correction upper estimate %.9g, depolarizing margin %.9g" %
          (choi, 1/r))
    return B


def solve(C):
    """Primal and dual residuals for the moving 16-dimensional summand."""
    E, dual = (2*P/3).astype(complex), np.zeros_like(C)
    utility = (C.mean(0)-C)/3
    for _ in range(2000):
        A = E+utility-dual.mean(0)+(I(16)-sum(E))/3
        w,U = np.linalg.eigh(A)
        Enew = (U*w.clip(min=0)[:,None,:]) @ adj(U)
        dual = Enew-A
        err = norm(Enew-E)
        E = Enew
        if err < 2e-14 and norm(sum(E)-I(16)) < 5e-14:
            break
    else:
        raise RuntimeError("No convergence")
    assert w[:,7].max()<0 and w[:,8].min()>.6
    Y0 = sum(C @ E)
    S = C - (Y0+adj(Y0))/2
    residual = max(norm(S @ E),norm(sum(E)-I(16)),norm(adj(Y0)-Y0))
    assert residual < 1e-12
    lam,Q = np.linalg.eigh(S)
    assert np.abs(lam[:,:8]).max() < 1e-12 and lam[:,8].min()>1.9
    return E, lam[:,8:], Q[:,:,:8], Q[:,:,8:], residual


def intertwiner(E,F, symmetric=False):
    """Least singular value for X -> (E_i X-X conjugate(F_i))_i."""
    m,k = E.shape[-1],F.shape[-1]
    A = np.vstack([kron(e,I(k))-kron(I(m),f.conj().T)
                   for e,f in zip(E,F)])
    if symmetric:
        i,j = np.triu_indices(m)
        A = (A[:,i*m+j]+A[:,j*m+i])/np.sqrt(2+2*(i==j))
    return np.linalg.svd(A,compute_uv=False)[-1]


def bracket(tau,B):
    E,positive,U,V,residual = solve(G+alpha*tau/(1-tau)*B)
    sv = [intertwiner(E,E,True),intertwiner(E,2*p2/3)]
    sv += [intertwiner(E,np.roll(E,j,axis=0)) for j in (1,2)]
    sv += [intertwiner(E,z[:,None,None]) for z in I(3)]
    mu = min(sv)
    assert mu>1e4*residual
    overlap = max(.5, norm(adj(U) @ np.roll(U,1,axis=0),
                           ord=2,axis=(-1,-2)).max())
    sigma2 = 1-2*overlap**2
    assert sigma2 > .45
    gamma = (1-tau)*min(((1-2*p)/3-2*t)/scale, 2*h, h*positive.min())/3
    lo = gamma*48*mu**2/(4*(2+6/sigma2))
    # Evaluate the slack on the original trine via squared amplitudes.
    # Three identical cyclic traces cancel the uniform prior factor 1/3.
    old = kron(v[:,:,None],I(8))*np.sqrt(2/3)
    hi = (1-tau)*h*norm(np.sqrt(positive)[:,:,None]*(adj(V) @ old))**2
    assert 0 < lo < hi
    print("%8.1e  %12.6g  %12.6g  %12.6g  %12.6g" %
          (tau,mu/tau,lo/tau**2,hi/tau**2,residual))
    return lo/tau**2,hi/tau**2


if __name__ == "__main__":
    B = direction()
    print("     tau        mu/tau     low/tau^2    high/tau^2   KKT residual")
    values = np.array([bracket(x,B) for x in (.01,.005,.0025,.001)])
    assert (values.max(0)/values.min(0) < 1.03).all()
    print("Finite n=12 bracket diagnostics passed (floating point).")
