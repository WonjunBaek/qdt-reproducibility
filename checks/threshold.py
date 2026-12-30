"""Exact binary mixture check in dimension six and inverse-residual certificates
for the eight- and sixteen-dimensional measurement thresholds. Python 3, NumPy, SymPy. Run with assertions enabled.
The only numerical proposals entering a proof are dyadic approximate inverses.
Their residuals and all claimed inequalities are checked by integer arithmetic.
"""
from fractions import Fraction as F
from functools import reduce
from math import lcm
import numpy as np
import sympy as sp

i = sp.I
Id = sp.eye
X = sp.Matrix([[0,1],[1,0]])
Y = sp.Matrix([[0,-i],[i,0]])
Z = sp.diag(1,-1)
kron = sp.kronecker_product

def vstack(*m): return sp.Matrix.vstack(*m)
def inv(m): return sp.Matrix(m).inv(method="DM").applyfunc(sp.expand)
def zero(m): assert m.applyfunc(sp.expand) == sp.zeros(*m.shape)
def frac(a):
    p,q = a.as_numer_denom()
    assert p.is_Integer and q.is_Integer
    return F(int(p),int(q))

def check_six():
    """Exact four-outcome example. The commutant must have complex dimension one."""
    def star(a, b):
        o = sp.zeros(2)
        return vstack(o.row_join(a).row_join(b),
                      a.H.row_join(o).row_join(o),
                      b.H.row_join(o).row_join(o))
    h = [kron(sp.diag(1, 2, 3), Id(2)), star(Id(2), Id(2)), star(i*X, i*Z)]
    theta = kron(Id(3), Y)
    zero(theta*theta.conjugate() + Id(6))
    comm = vstack(*(kron(a, Id(6))-kron(Id(6), a.T) for a in h))
    assert comm.rank() == 35
    states = [4*Id(6)+a for a in h]
    assert all(a.is_positive_definite for a in states)
    states = [a/a.trace() for a in states]
    povm = [a/3 for a in states]
    povm.append(Id(6)-sum(povm, sp.zeros(6)))
    for j, e in enumerate(povm):
        zero(theta*e.conjugate()*theta.H-e)
        branches = [(a if j==k else Id(6)-a if j==3 else sp.zeros(6))
                    for k, a in enumerate(states)]
        zero(sum(branches, sp.zeros(6))/3-e)
    print("r = 6, four effects, binary mixture and scalar commutant verified")


def example(r):
    s = r//2
    u = vstack(Id(s),sp.zeros(s))
    v = vstack(sp.zeros(s),Id(s))
    if r==8:
        h1,h2 = [2*Id(4)+kron(p,Id(2)) for p in (Z,X)]
        return [u,v,u+v,vstack(Id(2),i*X,i*Z,Id(2))],[h1,h2,Id(4),Id(2)]
    assert r==16
    f1 = sp.diag(*(x*Id(2)/16 for x in (1,2,3,4)))
    f2 = Id(8)/4
    for a,b,w in [(0,1,Id(2)),(0,2,Id(2)),(0,3,Id(2)),(1,2,i*X),(1,3,i*Z)]:
        f2[2*a:2*a+2,2*b:2*b+2]=w/16
        f2[2*b:2*b+2,2*a:2*a+2]=w.H/16
    f3 = Id(8)-f1-f2
    return [u,v,u+v],list(map(inv,[f1,f2,f3]))

# Gaussian-integer matrices are represented by a pair of object arrays.
def scaled(mats):
    parts=[[(frac(a),frac(b)) for a,b in (z.expand().as_real_imag() for z in m)] for m in mats]
    d=reduce(lcm,(c.denominator for row in parts for pair in row for c in pair),1)
    scaled_mats=[tuple(np.array([p[j].numerator*(d//p[j].denominator) for p in row],
        dtype=object).reshape(m.shape) for j in [0,1]) for m,row in zip(mats,parts)]
    return d,scaled_mats

def product(a,b,op=np.matmul):
    x,y = a
    u,v = b
    return op(x,u)-op(y,v),op(x,v)+op(y,u)

def sandwich(a,b):
    # Row-by-row vectorization of X -> a X b.
    return product(a,(b[0].T,b[1].T),np.kron)

def laplacian(R):
    r=R[0].rows
    d,ar = scaled(R)
    I = np.eye(r,dtype=object)
    unit = I,0*I
    trace=I.flatten()
    a = d*d*np.outer(trace,trace)
    b = a*0
    # A = tr(.) I/r + sum ad_R^2, with denominator r*d^2.
    for x in ar:
        xx = product(x,x)
        for y,z,c in [(xx,unit,1),(unit,xx,1),(x,x,-2)]:
            u,v = sandwich(y,z)
            a+=r*c*u
            b+=r*c*v
    return a,b,r*d*d

def supported_gram(V,G):
    T = [inv(v.H*G*v)*v.H*G*w for v in V for w in V]
    d,ar = scaled(T)
    blocks = [sandwich(x,(x[0].T,-x[1].T)) for x in ar]
    k = len(V)
    return tuple(np.block([[blocks[k*a+b][j] for b in range(k)] for a in range(k)])
                 for j in [0,1])+(d*d,)

def norm_bound(a):
    # Upper bound on induced complex infinity norm.
    return int(max((abs(a[0])+abs(a[1])).sum(1)))

def certify(raw):
    # For A with positive spectrum, ||A^{-1}|| <= ||B||/(1-||I-BA||).
    x,y,d=raw
    assert all(type(z) is int for w in (x,y) for z in w.flat)
    n=len(x)
    approx = np.linalg.inv((np.array(x,float)+1j*np.array(y,float))/d)
    q=1<<40
    b=tuple(np.array([int(round(q*z)) for z in arr.flat],dtype=object).reshape(n,n)
            for arr in [approx.real,approx.imag])
    u,v=product(b,(x,y))
    err=norm_bound((q*d*np.eye(n,dtype=object)-u,-v))
    assert err<q*d
    return F(q*d-err,d*norm_bound(b)), F(err,q*d)

def check(r):
    V,H=example(r)
    k=len(V)
    D = [v*h*v.H for v,h in zip(V,H)]
    U = kron(Id(r//2),Y)
    zero(U*U.conjugate()+Id(r))
    for h,d in zip(H,D):
        zero(h-h.H)
        for s in range(1,h.rows+1):
            assert frac(h[:s,:s].det(method="domain-ge"))>0
        zero(U*d.conjugate()*U.H-d)
    F0=sum(D,sp.zeros(r))
    G=inv(F0)
    R=[(G*d).applyfunc(sp.expand) for d in D]
    # R_i and Q_i below are in common unnormalized similarity coordinates.
    zero(sum(R,sp.zeros(r))-Id(r))
    Q=[Id(r)-G*v*inv(v.H*G*v)*v.H for v in V]
    masses = [frac(m.trace().expand()) for m in R]
    assert min(masses)>0 and sum(masses)==r
    ranks=[v.cols for v in V]
    ell=max((2*r-rank)/mass for rank,mass in zip(ranks,masses))
    for t,b,rank in zip(R,Q,ranks):
        zero(b*t)
        zero(b*b-b)
        assert frac(b.trace().expand())==r-rank
        zero(F0*b-b.H*F0)
    sigma2,err1=certify(supported_gram(V,G))
    lambda2,err2=certify(laplacian(R))
    gap=lambda2/(8*ell*(1+k/sigma2))
    if r==8:
        assert ell==F(945,88)
        s0,l0,target=F("0.02599"),F("0.00924"),F("6.94e-7")
    else:
        assert ell==F(96,13)
        s0,l0,target=F("0.14537"),F("0.0008158"),F("6.38e-7")
    # The printed spectral lower bounds alone reproduce the claimed risk bounds.
    assert sigma2>s0 and lambda2>l0
    printed=l0/(8*ell*(1+k/s0))
    assert gap>printed>target
    assert max(err1,err2)<F("1e-8")
    print("r =",r,"k =",k,"ranks",ranks,"masses",*[str(t) for t in masses])
    print("Residual upper bounds",float(err1),float(err2),"ell =",ell)
    print("Lower bounds (display only)",float(sigma2),float(lambda2),float(gap))
    print("Gap bound from the printed inputs",float(printed),">",float(target))
    return sigma2,lambda2,gap

if __name__=='__main__':
    if not __debug__: raise RuntimeError("Run without -O")
    check_six()
    check(8)
    check(16)
