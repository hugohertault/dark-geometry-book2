# (c) Hugo Hertault 2026, MIT License
# Book 2, ch.2: relative entropy, the modular free energy and the trace
import math, numpy as np
from scipy.linalg import expm, logm
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
rng=np.random.default_rng(7)
def rand_rho(n):
    A=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)); r=A@A.conj().T; return r/np.trace(r).real
def S(r): w=np.linalg.eigvalsh(r); w=w[w>1e-15]; return float(-(w*np.log(w)).sum())
def Srel(a,b): return float(np.real(np.trace(a@(logm(a)-logm(b)))))
n=5
H=rng.normal(size=(n,n)); K=(H+H.T)/2+3*np.eye(n)          # a modular Hamiltonian, arbitrary normalisation
Z=np.trace(expm(-K)).real; sig=expm(-K)/Z
rho=rand_rho(n)
Phi=np.trace(rho@K).real-S(rho)
ok(abs(Phi-(Srel(rho,sig)-math.log(Z)))<1e-9,'<K>_rho - S(rho) = S(rho||sigma) - ln Z  (Phi is a free energy, not a relative entropy)')
c=2.7; K2=K+c*np.eye(n); sig2=expm(-K2)/np.trace(expm(-K2)).real
ok(np.allclose(sig,sig2) and abs(Srel(rho,sig2)-Srel(rho,sig))<1e-9,'a c-number in K leaves sigma and S_rel unchanged')
ok(abs((np.trace(rho@K2).real-S(rho))-(Phi+c))<1e-9,'... but shifts Phi by c: vacuum energy enters Phi only through the normalisation of K')
# unitary-created excitation of the vacuum modular state: Delta S = 0, S_rel = Delta K
X=rng.normal(size=(n,n)); X=(X+X.T)/2; U=expm(1j*0.4*X)
rhoU=U@sig@U.conj().T
dK=np.trace(rhoU@K).real-np.trace(sig@K).real
ok(abs(S(rhoU)-S(sig))<1e-9 and abs(Srel(rhoU,sig)-dK)<1e-9,'unitary excitation: Delta S = 0 and S_rel = Delta<K> (local unitary example)')
# first law and Fisher: S_rel(sigma+eps d||sigma) = eps^2/2 * BKM ; Delta S - Delta K = -S_rel = O(eps^2)
d=rand_rho(n)-sig
for eps in (1e-2,5e-3):
    r=sig+eps*d; sr=Srel(r,sig); dS=S(r)-S(sig); dKe=np.trace(r@K).real-np.trace(sig@K).real
    print('   eps=%.0e  S_rel=%.3e  dK-dS=%.3e  S_rel/eps^2=%.5f'%(eps,sr,dKe-dS,sr/eps**2))
ok(abs((dKe-dS)-sr)<1e-12,'S_rel = Delta K - Delta S exactly (first law at first order, Fisher at second)')
# 2D CFT: thermal state on an interval of length L, relative to the vacuum, depends only on x = L/beta
def Srel2d(x,c=1.0):
    dK=math.pi**2*c*x**2/18          # 2 pi int (L^2/4 - y^2)/L * (pi c/6 beta^2) dy
    dS=(c/3)*math.log(math.sinh(math.pi*x)/(math.pi*x))
    return dK-dS
xs=np.linspace(0.01,5,400); vals=[Srel2d(x) for x in xs]
ok(min(vals)>=-1e-15,'2D CFT thermal state: S_rel(x) >= 0 on sampled x = L/beta')
ok(abs(Srel2d(0.01)/0.01**4 - Srel2d(0.005)/0.005**4)/ (Srel2d(0.005)/0.005**4) < 1e-3,'... and S_rel = O(x^4): first law cancels the O(x^2) term')
print('   S_rel(x) depends on L/beta only: under a Weyl rescaling L->e^s L, beta->e^s beta it is invariant (radiation drops out to all orders)')
# Phi at the conformal equilibrium of the trace article is negative: not a relative entropy
for D in (3,4,5,6):
    x=1.0; val=(D-2)/D*x**D - x**(D-2)
    ok(abs(val+2/D)<1e-12 and val<0,'D=%d: Phi_eq/S_eq = -2/D < 0'%D)
# Ball moments: cold-matter weight (R-r) vs conformal weight (R^2-r^2)/2R ; ratio (D+1)/D
import sympy as sp
r,R=sp.symbols('r R',positive=True)
for D in range(3,8):
    n_=D-1
    a=sp.integrate((R-r)*r**(n_-1),(r,0,R)); b=sp.integrate((R**2-r**2)/(2*R)*r**(n_-1),(r,0,R))
    f=sp.simplify(a/b)
    cgm=1+sp.Rational(1,2*D-D)   # 1 + 1/(2 Delta - D) at Delta = D
    ok(sp.simplify(f-sp.Rational(D+1,D))==0 and sp.simplify(f-cgm)==0,'D=%d: f=(D+1)/D = CGM/Speranza factor 1+1/(2Delta-D) at Delta=D'%D)
# UV factors for dust-like uniform perturbation, D=4
for Dl,name in ((3,'fermion mass psibar psi'),(2.5,'Delta=2.5'),(4,'Delta=D')):
    print('   UV factor 1+1/(2Delta-4) for %s: %.3f'%(name,1+1/(2*Dl-4)))
# Weight of vacuum entanglement: anomaly (massless) and finite-mass corrections for the Hubble diamond
a_SM=(4+5.5*45+62*12)/360
G=6.67430e-11; c0=2.99792458e8; hbar=1.054571817e-34; Mpc=3.0856775814e22; eV=1.602176634e-19
lP2=hbar*G/c0**3; RH=c0/(67.4e3/Mpc); S_BH=math.pi*RH**2/lP2; I=0.31
print('   a(SM) = %.3f ; anomaly term / area term in dS/dsigma = 4a/(2 I S_BH) = %.1e'%(a_SM,4*a_SM/(2*I*S_BH)))
mnu=0.05*eV/c0**2; lam=hbar/(mnu*c0)
print('   example massive neutrino m=0.05 eV: m l_H = %.1e ; (m l)^-2 = %.1e'%(RH/lam,(lam/RH)**2))
