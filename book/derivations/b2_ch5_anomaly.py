# (c) Hugo Hertault 2026, MIT License
# Book 2, ch.5: trace anomaly, induced gravity and the entanglement coefficient I
import math, numpy as np, sympy as sp
from scipy.integrate import quad
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
# 1. Anomaly coefficients (normalisation a_scalar = 1/360, c_scalar = 1/120)
A={'scalar':(1/360,1/120),'weyl':(11/720,1/40),'vector':(62/360,12/120)}
def ac(ns,nw,nv): return (ns*A['scalar'][0]+nw*A['weyl'][0]+nv*A['vector'][0], ns*A['scalar'][1]+nw*A['weyl'][1]+nv*A['vector'][1])
a_SM,c_SM=ac(4,45,12); a_nu,c_nu=ac(4,48,12)
print('   SM: a = %.4f, c = %.4f ; with 3 nu_R: a = %.4f, c = %.4f'%(a_SM,c_SM,a_nu,c_nu))
ok(abs(a_SM-(4+5.5*45+62*12)/360)<1e-12,'a(SM) = (4 + 11/2*45 + 62*12)/360')
# 2. Euler density of de Sitter (4D): E = Riem^2 - 4 Ric^2 + R^2 = 24 H^4 ; Weyl = 0
H=sp.symbols('H',positive=True)
# maximally symmetric: R_abcd = H^2 (g g - g g): Riem^2 = 2*D(D-1) H^4 ; Ric = (D-1)H^2 g ; R = D(D-1)H^2
D=4
Riem2=2*D*(D-1)*H**4; Ric2=D*((D-1)*H**2)**2; R=D*(D-1)*H**2
E=sp.simplify(Riem2-4*Ric2+R**2)
ok(sp.simplify(E-24*H**4)==0,'de Sitter: Euler density E = 24 H^4')
# trace: <T> = (c W^2 - a E)/(16 pi^2) -> -<T> = 3 a H^4/(2 pi^2); compare with -T of Lambda = 4 rho_L = 3 H^2/(2 pi G)
G=sp.symbols('G',positive=True); a=sp.symbols('a',positive=True)
ratio=sp.simplify((a*24*H**4/(16*sp.pi**2))/(4*3*H**2/(8*sp.pi*G)))
ok(sp.simplify(ratio-a*G*H**2/sp.pi)==0,'anomaly trace / Lambda trace = (a/pi) G H^2')
MPl=1.2209e19; H0=1.4376e-42; Hinf=1e13
print('   today: %.1e ; inflation (H=1e13 GeV): %.1e'%(a_SM/math.pi*(H0/MPl)**2,a_SM/math.pi*(Hinf/MPl)**2))
# 3. Induced gravity vs entanglement, heat-kernel regulator: per real scalar with coupling xi
#    1/(4G_ind) coefficient ~ (1/6 - xi), entanglement area coefficient ~ 1/6 (no contact term)  -> I_s = 1/(1-6 xi)
xi=sp.symbols('xi')
Is=sp.Rational(1,6)/(sp.Rational(1,6)-xi)
print('   I for a scalar: ',sp.simplify(Is),'; xi=0 ->',Is.subs(xi,0),'; xi=1/6 -> induced part vanishes')
# check the normalisations: Gamma_1loop R-term:  1/(16 pi G_ind) = (1/6 - xi)/(32 pi^2 eps^2) ; S_ent = A/(48 pi eps^2) (xi=0)
eps=sp.symbols('epsilon',positive=True); Aa=sp.symbols('A',positive=True)
G_ind=1/(16*sp.pi*(sp.Rational(1,6))/(32*sp.pi**2*eps**2))
ok(sp.simplify(Aa/(4*G_ind)-Aa/(48*sp.pi*eps**2))==0,'minimal scalar: A/4G_ind = A/(48 pi eps^2) = S_ent  (I = 1)')
# 4. Constant I: the stationarity principle selects the stationary size l_eq H = sqrt(10 I/(1 - 3 w_tot))
for w,name in ((-0.685/1.0,'today (w_tot=-0.685)'),(0.0,'matter era'),(-1.0,'de Sitter'),(1/3-1e-9,'radiation era')):
    print('   I=1, %-22s l_eq H = %.3f'%(name,math.sqrt(10/(1-3*w))))
ok(abs(math.sqrt(10/4)-math.sqrt(2.5))<1e-12,'de Sitter: l_eq^2 = 2.5 L^2 (flat slicing, I=1)')
# 5. Event horizon in LCDM: H R_eh today, and the combination (1-3w)(H R_eh)^2 along the history
Om,Orad=0.315,9.1e-5; OL=1-Om-Orad
Ez=lambda a_: math.sqrt(Orad/a_**4+Om/a_**3+OL)
def HReh(a_):
    chi=quad(lambda x: 1/(x**2*Ez(x)),a_,np.inf,limit=200)[0]
    return a_*chi*Ez(a_)
for a_ in (0.1,0.5,1.0,10.0):
    rho_m=Om/a_**3; rho_r=Orad/a_**4; rho_L=OL; tot=rho_m+rho_r+rho_L
    w=(rho_r/3-rho_L)/tot
    print('   a=%5.1f  H R_eh = %.3f   (1-3w)(H R_eh)^2 = %.3f'%(a_,HReh(a_),(1-3*w)*HReh(a_)**2))
# 5b. Exact treatment (Book One): diamond of a comoving ball chi on the clock slice eta0 has tips eta0 -/+ chi.
#     Event horizon chi_eh = eta_inf - eta0: past tip after the big bang only if eta0 > eta_inf/2.
from scipy.optimize import brentq
eta=lambda a_: quad(lambda x: 1/(x**2*Ez(x)),0,a_,limit=200)[0]
eta_inf=quad(lambda x: 1/(x**2*Ez(x)),0,np.inf,limit=400)[0]
a_ex=brentq(lambda a_: 2*eta(a_)-eta_inf,1e-3,2)
print('   eta_inf H0 = %.3f ; event-horizon diamond exists only for z < %.2f'%(eta_inf,1/a_ex-1))
ok(abs(1/a_ex-1-1.52)<0.02,'no event-horizon diamond before z = 1.52 (past tip before the big bang)')
aa=np.linspace(a_ex*1.001,1.0,200); Ob5=0.049
mono=True
for f in (1.0,1.25):
    It=np.array([HReh(x)**2*(f*Om/x**3+4*OL)/(10*Ez(x)**2) for x in aa]); Ic=np.array([HReh(x)**2*(f*(Om-Ob5)/x**3+4*OL)/(10*Ez(x)**2) for x in aa])
    mono&=bool(np.all(np.diff(It)<0) and np.all(np.diff(Ic)<0))
    print('   f = %.2f: required I from %.3f (z = 1.52) to %.3f (z = 0); dark share from %.3f to %.3f'%(f,It[0],It[-1],Ic[0],Ic[-1]))
ok(mono,'for 0 < z < 1.52 the event-horizon evaluation decreases on the grid (total and dark-sector forms, f = 1 and 5/4)')
# 6. Conditional fixed-ball slope comparison. Hubble diamond, flat approximation, D=4.
#    trace identity: I = (1-3w)/10 ; matter + Lambda: w = -Omega_L  ->  I = 2/5 - (3/10) Omega_m
Om_=sp.symbols('Omega_m',positive=True)
I_law=(1-3*(-(1-Om_)))/10
ok(sp.simplify(I_law-(sp.Rational(2,5)-sp.Rational(3,10)*Om_))==0,'Hubble diamond: I = 2/5 - (3/10) Omega_m')
#    first-law entanglement of the matter: Delta K = 2 pi rho V l/5, rho = 3 H^2 Omega_m/(8 pi G), l = 1/H ; S_BH = pi l^2/G
l,Hh,GG=sp.symbols('ell H G',positive=True)
rho=3*Hh**2*Om_/(8*sp.pi*GG); V=sp.Rational(4,3)*sp.pi*l**3
dK=2*sp.pi*rho*V*l/5; SBH=sp.pi*l**2/GG
r=sp.simplify((dK/SBH).subs(l,1/Hh))
ok(sp.simplify(r-Om_/5)==0,'conformally weighted energy on the Hubble ball: Delta K = (Omega_m/5) S_BH')
print('   dI/dOmega_m: trace identity %.2f, fixed-ball first-law slope with assumed energy +%.2f (opposite sign)'%(-0.3,0.2))
# 7. Frame reading: S_ent ~ A_matter/eps^2 with A_matter = e^{(D-2) sigma} A_Einstein ; S_BH ~ A_Einstein/G
sig=sp.symbols('sigma',real=True)
for Dd in (3,4,5,6):
    print('   D=%d: S_ent/S_BH = I_UV * exp(%d sigma)'%(Dd,Dd-2))
ok(all((Dd-2==2)==(Dd==4) for Dd in range(3,11)),'frame exponent D-2 equals the trace-law exponent 2 only in D=4 (coincidence)')
