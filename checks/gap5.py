"""Exact lower and upper bounds on the k=5, b=1/10 exclusion gap.

The floating-point Cholesky factor is only a proposal. Integer and rational
tests certify both bounds. The real basis in the upper certificate is fixed.
No global minimization over bases is assumed.
"""
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
import json
import numpy as np


def gram_test():
    # Here the ordinary simplex vectors are u_i (unit) and p_i=(2/sqrt(5))u_i.
    # Use s/Q for sqrt(5), m/(10Q) for c. Keep every subsequent step exact.
    Q = 10**12
    s,m = isqrt(5*Q**2),isqrt(99*Q**2)
    a = np.array([[1,1,1,1],[1,-1,-1,1],[-1,1,-1,1],[-1,-1,1,1],
                  [0,0,0,-4]],dtype=object)
    X = np.array([[0,1],[1,0]],dtype=object)
    Z = np.diag(np.array([1,-1],dtype=object))
    I = np.eye(2,dtype=object)
    # Gamma_1,2,3, Gamma_4/i.
    H = np.array([np.kron(X,I),np.kron(Z,X),np.kron(Z,Z),np.kron(Z,X@Z)])
    Id = np.eye(4,dtype=object)
    gr = H.copy()
    gr[-1] *= 0
    gi = H-gr
    gr,gi = gr.reshape(16,4),gi.reshape(16,4)  # 2G
    J = np.eye(16,dtype=object)
    A = np.zeros((256,256),dtype=object)
    B = A.copy()
    l = 400*Q**3    # Scale of X_i
    for v in a:
        p = v*np.array([5*Q,5*Q,5*Q,s],dtype=object)  # 10Q p_i
        u = v*np.array([s,s,s,Q],dtype=object)       # 4Q u_i
        R = sum(h*x for h,x in zip(H[:3],u[:3]))
        S = u[-1]*H[-1]
        # 40Q^2 times [(c-1) R_i - b I].
        Y = (m-10*Q)*R-4*Q**2*Id
        Z0 = (m-10*Q)*S
        xr = (l//(10*Q))*np.kron(p[:,None],Id) + s*(gr@Y-gi@Z0)
        xi = s*(gr@Z0+gi@Y)
        er = xr@xr.T+xi@xi.T
        ei = xi@xr.T-xr@xi.T
        # [E,[E,T]] in row-major vectorization.
        fr = er@er-ei@ei
        fi = er@ei+ei@er
        A += np.kron(fr,J)+np.kron(J,fr.T)-2*(np.kron(er,er.T)-np.kron(ei,ei.T))
        B += np.kron(fi,J)+np.kron(J,fi.T)-2*(np.kron(er,ei.T)+np.kron(ei,er.T))
    d=l**4
    A += d//16*np.outer(J.ravel(),J.ravel())
    assert (A==A.T).all() and (B==-B.T).all()
    # Approximate A+iB divided by d by mu I+L L^*, with L rounded to 2^-26.
    mu=F('0.004867')
    H0=(np.array(A,float)+1j*np.array(B,float))/float(d)
    L=np.linalg.cholesky(H0-float(mu)*np.eye(256))
    scale=2**26
    T,V=[np.rint(scale*f).astype(np.int64) for f in (L.real,L.imag)]
    # Every partial sum of 512 products fits in signed 64 bits.
    bound=125000000
    assert 512*bound**2 < 2**63
    assert all(w.min()>=-bound and w.max()<=bound for w in (T,V))
    P=(T@T.T+V@V.T).astype(object)
    R=(V@T.T-T@V.T).astype(object)
    assert d%mu.denominator==0
    A-=np.eye(256,dtype=object)*(d//mu.denominator*mu.numerator)
    error=abs(A*scale**2-d*P)+abs(B*scale**2-d*R)
    res=F(error.sum(axis=1).max(),d*scale**2)
    # Norm errors in X_i, E_i are <3/Q, 7/Q. Hence the commutator
    # Gram perturbation is at most 5*(14/Q)*(4+14/Q) < 300/Q.
    assert 5*14*(4+F(14,Q)) < 300
    assert mu-res-F(300,Q)>F('.00486')
    print('Cholesky residual bound',float(res),'lambda^2 > 0.00486')


def gap_lower():
    # Scalar bounds for k=5,b=1/10. D_i denote the positive diagonal
    # entries on the 2x2 slack blocks of Eq. (11). The other eigenvalue
    # is zero, so their sum is a lower bound on the nonzero spectrum.
    p,q,g,b=F(1,4),F(3,4),F(1,2),F(1,10)
    c,d=F('.9949'),F('.995')
    assert c*c<1-b*b<d*d
    def t(z):
        return q*b/(2*q*z-g*(1-2*b*b))
    assert F('.0748')<t(d)<t(c)<F('.075')
    assert p*(1-c-2*t(d)*b) < 0
    assert p*(1-d-2*t(c)*b) > -F('.003')
    assert g*t(c)+p*(2*t(c)*d+b)<F('.1')
    gamma=F('.82')
    assert 1-F('.075')-F('.003')-F('.1') > gamma
    for sign in [-1,1]:
        low_1 = p-F('.1') if sign==1 else p
        low_2 = q*(1-2*t(c))/(d-b) if sign==1 else q*(1+2*t(d))/(d+b)
        assert low_1+low_2 > gamma
    # sigma^2 from the exact identity (12); a lower bound on the
    # supported norm controls the projected off-diagonal terms.
    sigma2=F('.9')
    assert 1/(1+F('.24')**2/F('.52')) > sigma2
    assert 1/F('.76')-sigma2 < F('.645')**2
    # For e<.004, l<=e/gamma<.07^2. Otherwise the lower bound is immediate.
    assert F('.004')/gamma < F('.07')**2
    K=F('4.06')
    assert 2+(2*F('.645')+F('.07'))**2/sigma2 < K
    assert min(F('.004'),gamma*4*F('.00486')/K)/140 > F('2.80e-5')
    print('Global minimax gap above 2.80e-5 by the projected compression bound.')


def eig_positive(x):
    """Sylvester's criterion using fraction-free symmetric elimination."""
    assert (x == x.T).all()
    last = 1
    for i in range(len(x)):
        pivot = x[0, 0]
        assert type(pivot) is int and pivot > 0
        if len(x) == 1:
            break
        m = pivot*x[1:, 1:] - x[1:, :1] @ x[:1, 1:]
        assert (m % last == 0).all()
        x, last = m // last, pivot


def gap_upper():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    data = json.loads(Path(__file__).with_name("seed5.json").read_text())
    Q = data["Q"]
    assert type(Q) is int and Q == 10**15
    W, R, H = [np.array(data[key], dtype=object) for key in ("W","R","I")]
    assert W.shape == (20,16) and R.shape == H.shape == (16,16)
    assert all(type(x) is int for a in (W,R,H) for x in a.flat)
    # The operator norms of W*W-I and U*U-I are at most the row-sum bounds.
    # Consequently each polar factor differs by at most e in operator norm.
    eye = np.eye(16, dtype=object)
    e = F(1,10**12)
    dw = abs(W.T@W - Q**2*eye)
    du = abs(R.T@R + H.T@H - Q**2*eye) + abs(R.T@H - H.T@R)
    assert max(dw.sum(axis=1).max(), du.sum(axis=1).max()) <= Q**2*e

    # The four unit simplex vectors (sqrt(5) * signs, 1)/4 have an
    # even number of minus signs. The fifth is (0,0,0,-1).
    # Replace sqrt(5) by floor(Q sqrt(5))/Q. Norm error < 1/Q.
    s = isqrt(5*Q**2)
    b = F(1,10)
    c0 = F(isqrt(99*Q**2),10*Q)
    c1 = c0 + F(1,10*Q)
    assert c0*c0 <= 1-b*b <= c1*c1
    def t(c):
        return F(3,4)*b / (F(3,2)*c - F(1,2)*(1-2*b*b))
    j = int(Q*t(c1))
    assert 0 < F(j,Q) <= t(c1) <= t(c0) < F(j+2,Q) < F(1,10)
    # The costs C use I-u u^T plus t Gamma(u). The operator error due
    # to approximating u and t is <= (2 + 2 + 1/10)/Q < 5/Q.
    X = np.array([[0,1],[1,0]],dtype=object)
    Z = np.diag(np.array([1,-1],dtype=object))
    I = np.eye(2,dtype=object)
    gen = np.array([np.kron(X,I),np.kron(Z,X),np.kron(Z,Z),
                    np.kron(Z,X@Z)],dtype=object)
    vectors = [[s,s,s,Q],[s,-s,-s,Q],[-s,s,-s,Q],[-s,-s,s,Q],[0,0,0,-4*Q]]
    matrices = []
    for v in vectors:
        T = sum(x*g for x,g in zip(v[:3],gen[:3]))
        A = 16*Q**2*eye - np.kron(np.outer(np.array(v,dtype=object),v),np.eye(4,dtype=object))
        A += 4*j*np.kron(np.eye(4,dtype=object),T)
        B = 4*j*v[3]*np.kron(np.eye(4,dtype=object),gen[3])
        # Real part of (R+iH)(A+iB)(R+iH)^*, scaled by d=16 Q^4.
        matrices.append((R@A-H@B)@R.T+(R@B+H@A)@H.T)
    C = np.asarray(matrices)
    d = 16*Q**4
    assert (C == C.transpose(0,2,1)).all()
    # True fixed-basis costs have norm <= 1.1. Error after rounding
    # C and U is <= 5/Q*(1+e)^2 + 1.1*(2+e)*e < 4e.
    assert F(5,Q)*(1+e)**2 + F(11,10)*(2+e)*e < 4*e
    # W_i are real row blocks. Each fixed-basis true effect changes by
    # <= (2+e)e < 3e. One trace product therefore changes by less than
    # 16*(4+2*3)e = 160e. Summing five gives 800e in the raw objective.
    assert (2+e) < 3 and F(11,10)+4*e < 2
    blocks = W.reshape(5,4,16)
    effects = blocks.transpose(0,2,1) @ blocks
    product = (C@effects).sum(axis=0)
    D = 2*d*Q**2
    Y = product+product.T
    candidate = F(Y.trace(),D)
    upper = candidate + 800*e
    # A dual lower bound for the same fixed basis. Shift the symmetrized
    # product sum by 10^-9 I, then subtract another 4e I for input errors.
    shift = F(1,10**9)
    assert D % shift.denominator == 0
    for cost in C:
        eig_positive(2*Q**2*cost - Y + (D//shift.denominator)*eye)
    lower = candidate - 16*(shift+4*e)
    # Unrestricted raw optimum is tr(Y_0)=4(n*y+z), Eq. (10). Substitution
    # gives 4[q*(b^2+(1-c)^2)-2tb*(1+g*(1-c))]. Monotonicity in c follows
    # from b^2+(1-c)^2=2(1-c) and q > g*b*t, with t held fixed.
    def raw(c,tv):
        return 4*(F(3,2)*(1-c)-2*tv*b*(1+(1-c)/2))
    lo = raw(c1,t(c0))
    hi = raw(c0,t(c1))
    assert lo <= hi
    # Division by k Z0 = 140 converts raw excess to exclusion risk.
    lower_fixed = (lower-hi)/140
    upper_global = (upper-lo)/140
    assert F('5.19652e-5') < lower_fixed < upper_global < F('5.19655e-5')
    print("Fixed-basis SDP excess (display only)", float(lower_fixed), float(upper_global))
    print("Global minimax gap below 5.19655e-5 by the feasible symmetrized seed.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    gram_test()
    gap_lower()
    gap_upper()
