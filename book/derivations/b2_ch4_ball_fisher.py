# (c) Hugo Hertault 2026, MIT License
"""Book 2, ch.4: Fisher information of the vacuum of a ball along the conformal direction (m -> m e^{d sigma}),
free massive scalar in 3+1 dimensions on the radial lattice of Book One (b1_ch6_modular_ball.py), lattice spacing 1.
Reduced Gaussian state of the ball, sigma = 2 cov = diag(2X, 2P). The quantum Fisher information solves the Lyapunov
form d sigma = sigma L sigma + Omega L Omega (Monras 2013; Safranek 2018), F = Tr(d sigma L)/2, in the Williamson basis.
Default: check a one-mode thermal example, the pure limit, one reference
value and one stored radius, then fit the stored table. --run replaces the table.
"""
import numpy as np, json, os, math
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
def radialK(NT,m,l):
    j=np.arange(1,NT+1,dtype=float)
    d=m*m+l*(l+1)/j**2+(j+0.5)**2/j**2+np.where(j>1,(j-0.5)**2/j**2,0)
    off=-(j[:-1]+0.5)**2/(j[:-1]*(j[:-1]+1))
    return np.diag(d)+np.diag(off,1)+np.diag(off,-1)
def qfi_gauss(SX,SP,dSX,dSP,tol=1e-12):
    ex,Ox=np.linalg.eigh(SX); Xh=(Ox*np.sqrt(ex))@Ox.T; Xmh=(Ox/np.sqrt(ex))@Ox.T
    lam,U=np.linalg.eigh(Xh@SP@Xh)
    Rp=U.T@(Xh@(dSP+SP@dSX@SP)@Xh)@U
    den=lam[:,None]*lam[None,:]-1; Ap=np.where(np.abs(den)>tol,Rp/np.where(np.abs(den)>tol,den,1),0)
    A=Xmh@(U@Ap@U.T)@Xmh; C=SX@A@SX-dSX
    return 0.5*(np.trace(dSX@A)+np.trace(dSP@C))
def ball_F(n,NT,m,l):
    e,O=np.linalg.eigh(radialK(NT,m,l))
    f=lambda g: (O*g)@O.T
    X,P=f(1/(2*np.sqrt(e))),f(np.sqrt(e)/2); dX,dP=f(-m*m/(2*e**1.5)),f(m*m/(2*np.sqrt(e)))   # d/dsigma = m d/dm
    Fg=0.5*np.sum((m*m/e)**2)
    return qfi_gauss(2*X[:n,:n],2*P[:n,:n],2*dX[:n,:n],2*dP[:n,:n]),Fg
def total(n,NT,m,rel=1e-4):
    """sum over l of (2l+1) F_l; at large l, F_l ~ l^-4, so the tail beyond L is ~ (2L+1) F_L L/2 (added)."""
    Ft=Fgt=0.0; l=0
    while True:
        F,Fg=ball_F(n,NT,m,l); Ft+=(2*l+1)*F; Fgt+=(2*l+1)*Fg
        if l>20 and (2*l+1)*F*l/2<rel*Ft: return Ft+(2*l+1)*F*l/2,Fgt,l
        l+=1
def fit(rows):
    R=np.array([r['n']+0.5 for r in rows]); F=np.array([r['F_ball'] for r in rows])
    A=np.vstack([R**3,R**2,R,np.ones_like(R)]).T; return np.linalg.lstsq(A,F,rcond=None)[0]
if __name__=='__main__':
    import sys
    # sigma=nu I, nu=2 mean occupation + 1. Its geometric Fock
    # distribution gives Fisher information 1/(nu**2-1) for nu.
    v=1.7; U=np.ones((1,1)); Q=qfi_gauss(v*U,v*U,U,U)
    z=(v-1)/(v+1); j=np.arange(200); p=(1-z)*z**j
    fock=np.sum(p*(2/(v+1)**2*(j/z-1/(1-z)))**2)
    ok(abs(Q-1/(v*v-1))<1e-12 and abs(Q-fock)<1e-12,'one-mode thermal QFI vs geometric Fock probabilities')
    F,Fg=ball_F(30,30,0.5,0); ok(abs(F-Fg)<1e-9*Fg,'pure limit n = NT: F = (1/2) sum (d ln omega/d sigma)^2')
    F,_=ball_F(20,30,0.5,5); ok(abs(F-0.4360649376)<1e-8,'agrees with one stored reference (l = 5)')
    path=os.path.join(os.path.dirname(os.path.abspath(__file__)),'lattice_runs','fisher_ball.json')
    if len(sys.argv)>1 and sys.argv[1]=='--run':      # recompute everything (about 30 min on 4 cores)
        rows=[]
        for m,NT,ns in ((0.1,220,(16,24,32,40,48,56)),(0.15,220,(16,24,32,40,48,56)),(0.2,220,(16,24,32,40,48,56)),
                        (0.3,300,(8,12,16,20,24,28,32)),(0.5,300,(8,12,16,20,24,28,32)),(0.7,150,(8,12,16,20,24,28,32)),
                        (1.0,150,(8,12,16,20,24,28,32))):
            for n in ns:
                Fb,_,lmax=total(n,NT,m); rows.append(dict(m=m,NT=NT,n=n,lmax=lmax,F_ball=float(Fb))); print(rows[-1],flush=True)
        json.dump(rows,open(path,'w'),indent=1)
    rows=json.load(open(path))
    r0=[r for r in rows if r['m']==0.3 and r['n']==16][0]; Fb,_,_=total(16,r0['NT'],0.3)
    ok(abs(Fb-r0['F_ball'])<1e-8*Fb,'stored run reproduced (m = 0.3, n = 16): F_ball = %.6f'%Fb)
    res=[]
    for m in sorted(set(r['m'] for r in rows)):
        c=fit([r for r in rows if r['m']==m]); res.append((m,c[0]/(m**3/12),c[1]/m**2,c[2]/m))
        print('   m a = %.2f : volume coeff / (m^3/12) = %.4f ; area coeff b/m^2 = %.4f ; linear c/m = %+.4f'%res[-1])
    res=np.array(res); s=res[:,0]<=0.3
    pv=np.polyfit(res[s,0]**2,res[s,1],1); pb=np.polyfit(res[s,0]**2,res[s,2],1)
    print('   continuum (m a -> 0): volume coeff = %.4f x m^3/12 ; b/m^2 = %.4f ; beta = b/(4 pi m^2) = %.5f'%(pv[1],pb[1],pb[1]/(4*math.pi)))
    ok(abs(pv[1]-1)<2e-3,'extrapolated volume term within tolerance of m^3 V/(16 pi)')
    ok(0.026<pb[1]<0.030 and np.all(res[:,2]>0),'positive extrapolated boundary coefficient in this sample: F_ball = m^3 V/(16 pi) + 0.028 (m R)^2')
    print('   relative size of the boundary term: 12 x %.4f/(mR) = %.3f/(mR)'%(pb[1],12*pb[1]))
