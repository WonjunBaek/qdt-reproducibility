"""Optional search for candidate 5-action real POVMs. Requires SciPy.

The supplied seed5.json suffices for gap5.py, which does not use SciPy.
The last digits of a fresh candidate can depend on numerical libraries.
Usage: python propose5.py new_candidate.json
For an exact check of a fresh proposal, copy gap5.py into a new folder
beside a copy of the proposal named seed5.json, then run that copy.
"""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize

def adj(x):
    return x.conj().swapaxes(-1,-2)

def polar(x):
    u,l,v = np.linalg.svd(x,full_matrices=False)
    m = u@v
    def grad(d):
        f = adj(m)@d
        omega = v@(f-adj(f))@adj(v)/(l[:,None]+l)
        return ((d-m@f)@adj(v)/l+m@adj(v)@omega)@v
    return m,grad

def pack(w,u):
    return np.r_[w.ravel(),u.real.ravel(),u.imag.ravel()]

def unpack(x):
    w = x[:320].reshape(20,16)
    v = x[320:].reshape(2,16,16)
    return w,v[0]+1j*v[1]

def propose():
    n,k,D,r,b = 4,5,4,16,.1
    p = 1/n
    q,g = 1-p,1-2*p
    c = np.sqrt(1-b*b)
    t = q*b/(2*q*c-g*(c*c-b*b))
    a=n/k
    I=np.eye(r)
    X,Y,Z=(np.array(a) for a in ([[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]))
    gens=np.array([np.kron(X,np.eye(2)),np.kron(Z,X),np.kron(Z,Z),np.kron(Z,Y)])
    G=gens.reshape(r,D)/np.sqrt(n)
    Gp=G.real.copy()/np.sqrt(q)
    f=np.array([[1,1,1,1/np.sqrt(5)],[1,-1,-1,1/np.sqrt(5)],
                [-1,1,-1,1/np.sqrt(5)],[-1,-1,1,1/np.sqrt(5)],
                [0,0,0,-4/np.sqrt(5)]]).T/2
    P=np.array([np.kron(u[:,None],np.eye(D)) for u in f.T])
    R=np.einsum('ij,jab->iab',f.T,gens)/np.sqrt(a)
    C=I-P@adj(P)/a+t*np.kron(np.eye(n),R)
    y=p*(1-c-2*t*b)
    h=g*t+p*(2*t*c+b)
    z=q-y-g*t-q*(1-2*t)/(c-b)
    S=C-(y*I+z*G@adj(G)+h*(P@R@adj(P)).sum(0))
    def fg(x):
        w,u=unpack(x)
        W,gw=polar(w)
        U,gu=polar(u)
        V=W@U
        Sx=(V.reshape(k,D,r)@S).reshape(k*D,r)
        loss=np.vdot(V,Sx).real
        return loss,2*pack(gw((Sx@adj(U)).real),gu(adj(W)@Sx))
    e=b*np.sqrt(q)
    Y=P+(np.sqrt(1-e*e)-1)*Gp@(adj(Gp)@P)-e*Gp/np.sqrt(k)
    x=pack(adj(Y).reshape(20,16),I)
    x+=.001*np.random.default_rng(734).normal(size=x.shape)
    sol=minimize(fg,x,jac=True,method='L-BFGS-B',
                 options=dict(gtol=2e-12,ftol=1e-16,maxiter=1000,maxcor=25))
    print("Proposed excess (floating-point only)",sol.fun/140)
    w,u=unpack(sol.x)
    W,U=polar(w)[0],polar(u)[0]
    scale=10**15
    data={key:np.rint(v*scale).astype(np.int64).tolist()
          for key,v in zip(['W','R','I'],[W,U.real,U.imag])}
    data['Q']=scale
    return data

if __name__=="__main__":
    if len(sys.argv)!=2:
        raise SystemExit('Usage: python propose5.py new_candidate.json')
    path=Path(sys.argv[1])
    data=propose()
    with path.open('x',encoding='utf-8') as f:
        json.dump(data,f,separators=(',',':'))
