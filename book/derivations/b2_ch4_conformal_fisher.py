# (c) Hugo Hertault 2026, MIT License
# Book 2, ch.4: Fisher information of the vacuum along the conformal direction (sigma -> sigma + d sigma
# rescales every mass, m -> m e^{d sigma}, at fixed reference lengths).
import math, numpy as np, sympy as sp
from scipy.integrate import quad
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
# 1. One oscillator: QFI of the ground state in ln(omega) is 1/2
x,w=sp.symbols('x omega',positive=True)
psi=(w/sp.pi)**sp.Rational(1,4)*sp.exp(-w*x**2/2)
dpsi=sp.diff(psi,w)*w      # d/d ln omega
F=4*(sp.integrate(dpsi**2,(x,-sp.oo,sp.oo))-sp.integrate(psi*dpsi,(x,-sp.oo,sp.oo))**2)
ok(sp.simplify(F-sp.Rational(1,2))==0,'QFI of an oscillator ground state in ln(omega) = 1/2')
# 2. Free real scalar, 3+1: F/V = int d^3k/(2pi)^3 (1/2)(m^2/omega^2)^2 = m^3/(16 pi)
k,m=sp.symbols('k m',positive=True)
Fs=sp.integrate(4*sp.pi*k**2/(2*sp.pi)**3*sp.Rational(1,2)*(m**2/(k**2+m**2))**2,(k,0,sp.oo))
ok(sp.simplify(Fs-m**3/(16*sp.pi))==0,'scalar: F/V = m^3/(16 pi)  (finite)')
# 1+1: F/L = m/8
Fs1=sp.integrate(2/(2*sp.pi)*sp.Rational(1,2)*(m**2/(k**2+m**2))**2,(k,0,sp.oo))
ok(sp.simplify(Fs1-m/8)==0,'scalar 1+1: F/L = m/8')
# finite box check: discrete mode sum -> continuum
L=60.0; mm=1.0; n=np.arange(-4000,4001); kk=2*np.pi*n/L
Fbox=np.sum(0.5*(mm**2/(kk**2+mm**2))**2)
ok(abs(Fbox/L-mm/8)<1e-3,'1+1 box of length 60: mode sum F/L = %.5f vs m/8 = %.5f'%(Fbox/L,mm/8))
# 3. Dirac fermion, 3+1: each (k, helicity) pair is a two-level rotation by dtheta = (1/2) m k/omega^2 dsigma
#    F/V = int d^3k/(2pi)^3 * 2 * 4 * (1/4) m^2 k^2/omega^4 = (m^2/pi^2) int k^4/(k^2+m^2)^2 dk  -> UV divergent
Lam=sp.symbols('Lambda',positive=True)
Ff=sp.integrate(m**2/sp.pi**2*k**4/(k**2+m**2)**2,(k,0,Lam))
lead=sp.limit(Ff/Lam,Lam,sp.oo); sub=sp.limit(Ff-lead*Lam,Lam,sp.oo)
print('   Dirac: F/V =',lead,'* Lambda +',sp.simplify(sub),'+ O(1/Lambda)')
ok(sp.simplify(lead-m**2/sp.pi**2)==0 and sp.simplify(sub+3*m**3/(4*sp.pi))==0,'Dirac: F/V = m^2 Lambda/pi^2 - 3 m^3/(4 pi)')
# check two-level QFI: |psi> = cos t|0> + sin t|1>, F = 4 (dt)^2
t=sp.symbols('t'); v=sp.Matrix([sp.cos(t),sp.sin(t)]); dv=v.diff(t)
ok(sp.simplify(4*((dv.T*dv)[0]-((v.T*dv)[0])**2)-4)==0,'two-level rotation: QFI = 4 per unit angle^2')
# 4. Criterion: UV-finite density iff 2 Delta < D + 1 (fidelity susceptibility); scalar mass Delta=2 ok, fermion Delta=3 not
for name,Dl in (('scalar mass phi^2',2),('fermion mass psibar psi',3),('QCD trace F^2',4)):
    print('   %-24s Delta=%d : 2Delta-(D+1) = %+d -> %s'%(name,Dl,2*Dl-5,'finite' if 2*Dl<5 else 'UV divergent ~ Lambda^%d'%(2*Dl-5)))
# 5. Conformal field: dilatation is a unitary symmetry of the vacuum -> F = 0 (mode sum with m=0 vanishes)
ok(sp.integrate(4*sp.pi*k**2*sp.Rational(1,2)*(0/(k**2+1))**2,(k,0,sp.oo))==0,'massless: F = 0')
# 6. Standard Model numbers (GeV units): bosonic finite part vs fermionic cutoff part with Lambda = M_Pl
GeV=1.0; mW,mZ,mH,mt=80.37,91.19,125.2,172.6; MPl=1.2209e19
Fb=(6*mW**3+3*mZ**3+mH**3)/(16*math.pi)
Ff_top=3*mt**2*MPl/math.pi**2
print('   bosons (W+-, Z: 3 pol. each, H): F/V = %.2e GeV^3 ; top quark with Lambda = M_Pl: F/V = %.2e GeV^3'%(Fb,Ff_top))
RH=1.3936e26/1.97327e-16   # Hubble radius in GeV^-1 (H0 = 67.4)
V=4*math.pi/3*RH**3
print('   Hubble volume: V = %.2e GeV^-3 ; Cramer-Rao on sigma: bosons only %.1e ; with top %.1e'%(V,1/math.sqrt(Fb*V),1/math.sqrt(Ff_top*V)))
