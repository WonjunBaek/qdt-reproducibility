"""Independent numerical regression and exact scalar tests for the hierarchy.
The general proof is analytic. Dense tests run on 4 and 12 Clifford directions.
Use Python 3 + NumPy, with one BLAS thread if available.
"""
from fractions import Fraction as F
import numpy as np

def close(a,b,tol=3e-10):
    assert np.max(np.abs(a-b)) < tol, np.max(np.abs(a-b))

def adj(x):
    return x.conj().T

def generators(n):
    X,Y,Z = (np.array(a) for a in ([[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]))
    for m in range(n//2):
        for g in (X,Y):
            v = np.array([[1.]])
            for j in range(n//2):
                v = np.kron(v, Z if j<m else g if j==m else np.eye(2))
            yield v

def scalar_checks():
    # Pythagorean pairs c,b. Test all signs with exact rational arithmetic.
    for n in (4,12,20,28,36,44,84,804,80004):
        p_n=F(1,n)
        q_n=1-p_n
        g=1-2*p_n
        for z in [F(1,20),F(1,40),F(1,10**4)]:
            c=(1-z*z)/(1+z*z)
            b=2*z/(1+z*z)
            assert c*c+b*b==1 and 0<b<=F(1,10)
            t=q_n*b/(2*q_n*c-g*(c*c-b*b))
            y=p_n*(1-c-2*t*b)
            h_Y=g*t+p_n*(2*t*c+b)
            s0=q_n-y-g*t-q_n*(1-2*t)/(c-b)
            for s in (-1,1):
                x=p_n-y+s*(g*t-h_Y)
                w=q_n-y-s0-s*g*t
                assert x+p_n*(2*t-s)*(c*s-b)==0
                assert q_n*(2*t-s)+w*(c*s-b)==0
                assert F(1,2)<w and x+w<2 and x*w==p_n*q_n*(2*t-s)**2
            assert t+abs(y)+abs(h_Y)<F(1,2)
    print("54 rational null-vector tests passed")

def constants():
    # Check upper enclosures of positive radicals by squaring. Section IV B
    # uses k >= 5, n/k < 1, c^2 >= .99, 0 < b <= .1 and alpha = 3/4.
    alpha, beta, b, c2 = F(3,4), F(4,5), F(1,10), F(99,100)
    w, u = F("1.096"), F("1.155")
    assert w*w > F(6,5) and u*u*alpha > 1
    assert w*(2*u + 1/alpha) < 4
    x, y, z = F("1.124"), F(".058"), F(".024")
    assert x*x*beta*c2 > 1
    assert y*y*beta*5*alpha > b*b
    assert z*z*25*alpha > b*b
    assert x+y+z < F("1.21")
    sigma2 = 1 - F("2.4")/5
    assert sigma2 == F(".52")
    assert 2 + (1+u)**2/sigma2 < 11
    assert 16*11*F("1.21")**2 < 258
    # Table I displays the lower bounds rounded down to three digits.
    for k, display, unit in [(5, F("3.10e-7"), F("1e-9")),
                             (13, F("1.76e-8"), F("1e-10"))]:
        assert display <= b*b/(258*k**3) < display+unit
    # Uniform bound in IV C. The cubic identity is checked in increasing degree.
    assert F(".866")**2 < F(3,4)
    assert F(".99498")**2 < F(".99")
    assert F(".00502")*(1+1/(2*F(".866"))) < F(".008")
    assert F(75,56)*F("1.008")/F("1.866") < F(3,4)
    assert np.array_equal(np.convolve([-4,1],[-28,-35,38]),[112,112,-187,38])
    print("Exact rational bounds verified for 1.21, 258, 3/4 and Table I")

def dense(n,b=.1):
    k=n+1
    D=1<<(n//2)
    r=n*D
    p_n=1/n
    q_n=1-p_n
    g=1-2*p_n
    c=np.sqrt(1-b*b)
    a=n/k
    t=q_n*b/(2*q_n*c-g*(c*c-b*b))
    y=p_n*(1-c-2*t*b)
    h_Y=g*t+p_n*(2*t*c+b)
    z=q_n-y-g*t-q_n*(1-2*t)/(c-b)
    I=np.eye(D)
    Gens=np.array(list(generators(n)))
    T=I
    for mat in Gens[1::2]:
        T=T@mat
    close(T@T.conj(),-I)
    close(T@Gens.conj()@adj(T),Gens)
    J=T
    for mat in Gens[:-1]:
        J=mat@J
    close(J@J.conj(),I)
    close(J@Gens[:-1].conj()@adj(J),Gens[:-1])
    close(J@Gens[-1].conj()@adj(J),-Gens[-1])
    v=np.eye(k)-1/k
    # Put the last simplex vertex on the deleted coordinate axis.
    frame=np.roll(np.linalg.qr(v[:,[-1]+list(range(n-1))])[0].T,-1,axis=0)
    close(abs(frame[-1,-1]),np.sqrt(a))
    P=[np.kron(u[:,None],I) for u in frame.T]
    R=np.einsum('ij,jab->iab',frame.T,Gens)/np.sqrt(a)
    G=sum(z@w for z,w in zip(P,R))/np.sqrt(k)
    close(G,Gens.reshape(r,D)/np.sqrt(n))
    Gp=G.copy()/np.sqrt(q_n)
    Gp[-D:]=0
    def block(i,Q):
        return P[i]+(c-1)*Q@(adj(Q)@P[i])-b*Q/np.sqrt(k)
    B=np.vstack([(c*I+b*m)/np.sqrt(k) for m in R])
    X=np.hstack([block(i,G) for i in range(k)])
    Xp=np.hstack([block(i,Gp) for i in range(k)])
    close(X@adj(X),np.eye(r))
    close(Xp@adj(Xp),np.eye(r))
    close(X@B,0)
    close(adj(X)@X,np.eye(k*D)-B@adj(B))
    close(np.linalg.norm(X-Xp)**2,2*D*(p_n*(1-c)**2+b*b*(1-np.sqrt(q_n))))
    dual=y*np.eye(r)+z*G@adj(G)+h_Y*sum(x@w@adj(x) for x,w in zip(P,R))
    tr=(2-p_n)*r
    values=[]
    upper=0
    for i in range(k):
        C=np.eye(r)-P[i]@adj(P[i])/a+t*np.kron(np.eye(n),R[i])
        rho=(np.eye(r)+C)/tr
        close(np.trace(rho),1)
        S=C-dual
        x,xp=block(i,G),block(i,Gp)
        close(S@x,0)
        close((J@xp.reshape(n,D,D).conj()@adj(J)).reshape(r,D),xp)
        if n==4 or i==0:
            l=np.linalg.eigvalsh(S)
            close(l[:D],0)
            assert l[D]>.5 and l[-1]<2
        values.append(np.trace(adj(x)@rho@x).real)
        upper+=np.trace(adj(xp)@S@xp).real/(tr*k)
    close(np.array(values),(r+np.trace(dual).real)/(k*tr))
    lower=b*b/(258*k**3)
    zeta=1-c
    formula=(2*t*b*(1-np.sqrt(q_n))*(1+zeta*(1+2/(n*np.sqrt(q_n))))
             -zeta*zeta/(n*n))/(k*(2*n-1))
    close(upper,formula,1e-14)
    assert lower<=upper<=.75*b*b/k**3
    if b==.1:
        # Only the quoted seed excesses use floating-point calculations.
        shown = {5:5.77e-5,13:2.61e-6}
        assert float(format(upper, ".3g"))==shown[k]
    print("k",k,"r",r,"quantum risk",values[0],"proved lower",lower,"symmetrized seed upper",upper)

if __name__=='__main__':
    if not __debug__: raise RuntimeError("Enable assertions")
    scalar_checks()
    constants()
    for n in [4,12]:
        for b in [.1,.02]: dense(n,b)

