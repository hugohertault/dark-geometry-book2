# (c) Hugo Hertault 2026, MIT License
# Book 2, ch.8: an electron mass tied to the total pressure (checks and robustness tests)
import math, numpy as np
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
h=0.674; Ogh2=2.47e-5; Onu1=Ogh2*7/8*(4/11)**(4/3)*3.044/3   # one massless neutrino species
Omh2=0.1430; Obh2=0.0224
Om=Omh2/h**2; Ob=Obh2/h**2; Oc=Om-Ob
# 1. X = max(0, 3 w_tot) = max(0, 1 - 10 I): the coupling switches off when I reaches its matter-era value 1/10
w=np.linspace(-1,1/3,7); ok(np.allclose(np.maximum(0,3*w),np.maximum(0,1-10*(1-3*w)/10)),'X = max(0, 1 - 10 I)')
# 2. switch-off redshift: w_tot = 0 <=> p_gamma + p_nu = rho_Lambda (dust has no pressure). Fermi-Dirac neutrinos,
#    parameters h = 0.68, Omega_Lambda = 0.69 as in the tensions paper (z_off = 11.3 for massless neutrinos).
from scipy.optimize import brentq
hT,OLT=0.68,0.69; T0=2.7255*8.617333e-5; Tnu0=T0*(4/11)**(1/3)*(3.044/3)**0.25; rhoL=OLT*8.0992e-11*hT**2
xq=np.linspace(1e-6,40,40001); dxq=xq[1]-xq[0]; occ=1/(np.exp(xq)+1)
def p_nu(m,z):
    T=Tnu0*(1+z); q=xq*T; return np.sum(q**4/(3*np.sqrt(q**2+m**2))*occ)*dxq*T/np.pi**2
def zoff_fd(ms): return brentq(lambda z: (np.pi**2/45)*(T0*(1+z))**4+sum(p_nu(m,z) for m in ms)-rhoL,5,40)
NO0=[0,np.sqrt(7.42e-5),np.sqrt(2.515e-3)]; IO0=[0,np.sqrt(2.498e-3-7.42e-5),np.sqrt(2.498e-3)]
zz={k:zoff_fd(v) for k,v in {'massless':[0,0,0],'one 0.06 eV':[0,0,0.06],'NO m1=0':NO0,'IO m3=0':IO0,'degenerate 0.3 eV':[0.1]*3}.items()}
for k,v in zz.items(): print('   z_off (%s) = %.2f'%(k,v))
print('   non-relativistic limit: %.2f'%((3*OLT/(2.47e-5/hT**2))**0.25-1))
ok(abs(zz['massless']-11.3)<0.05 and abs(zz['degenerate 0.3 eV']-12.8)<0.05 and abs(zz['NO m1=0']-11.8)<0.05,'z_off = 11.3 (massless), 11.8 (NO, m1 = 0), 12.8 (sum 0.3 eV)')
# 3. profile delta/delta* = (X/X*)^(1/2), with 3 massless neutrinos, matter + radiation + Lambda
Or=(Ogh2+3*Onu1)/h**2; OL=1-Om-Or
def X(z):
    a=1/(1+z); rr,rm=Or/a**4,Om/a**3; return max(0,3*(rr/3-OL)/(rr+rm+OL))
Xs=X(1090); print('   X* = X(1090) = %.4f'%Xs)
for z in (11.3,12,15,20,30,50,100,300,1090,1e4,1e6):
    print('   z = %8.1f  delta/delta* = %.3f'%(z,(X(z)/Xs)**0.5))
d15=(X(15)/Xs)**0.5; d20=(X(20)/Xs)**0.5
print('   21-cm hyperfine frequency ~ m_e^2: shift 2 delta = %.2f delta* at z=15, %.2f delta* at z=20'%(2*d15,2*d20))
# 4. monotonicity and early dark energy: total form vs form for the dark sector only (EDE counted in the dark sector)
def hist(f,zc,wn):
    a=np.logspace(-6,0,20001); ac=1/(1+zc); x=(a/ac)**(3*(1+wn))
    base=lambda a: Or/a**4+Om/a**3+OL
    A=f*base(ac)/(1-f); rE=2*A/(1+x); wE=-1+(1+wn)*x/(1+x)
    rr,rb,rc=Or/a**4,Ob/a**3,Oc/a**3; tot=rr+rb+rc+OL+rE
    I=(1-3*(rr/3-OL+wE*rE)/tot)/10; Icl=(rc+4*OL+(1-3*wE)*rE)/(10*tot)
    m=a>1e-5; return I[m],Icl[m]
def fmax(zc,wn,k):
    lo,hi=0.0,0.3
    for _ in range(40):
        f=(lo+hi)/2; y=hist(f,zc,wn)[k]
        if np.all(np.diff(y)>=-1e-12): lo=f
        else: hi=f
    return lo
art={(0.5,1500):0.040,(0.5,3500):0.050,(0.5,8000):0.046,(1.0,1500):0.024,(1.0,3500):0.028,(1.0,8000):0.024}
good=True
for (wn,zc),fa in art.items():
    ft,fc=fmax(zc,wn,0),fmax(zc,wn,1); good&=abs(ft-fa)<0.004 and fc<ft
    print('   w_n=%.1f z_c=%5d: total law f<=%.3f (article %.3f), dark-sector law f<=%.3f'%(wn,zc,ft,fa,fc))
ok(good,'total-law EDE bounds reproduced within 0.004; the dark-sector law is stricter in every case')
# 5. zero-point energy: Delta rho = m_e^4 delta/(4 pi^2) against the density at recombination
me=0.510999e6; rho_c=8.0992e-11*h**2   # eV^4 (8.0992e-47 GeV^4 h^2)
rho_rec=rho_c*(Om*(1091)**3+Or*(1091)**4)
for d in (0.005,0.01):
    print('   delta = %.3f: Delta rho_vac = %.1e eV^4 = %.0e rho(z=1090)'%(d,me**4*d/(4*math.pi**2),me**4*d/(4*math.pi**2)/rho_rec))
ok(abs(me**4*0.01/(4*math.pi**2)-1.7e19)/1.7e19<0.05,'Delta rho_vac(1%) = 1.7e19 eV^4 (article, Table 11)')

from scipy.optimize import minimize_scalar
zc=3500; ac=1/(1+zc); ff=fmax(zc,0.5,0)
base=lambda a: Or/a**4+Om/a**3+OL
def frac(a):
    e=2*ff/(1-ff)*base(ac)/(1+(a/ac)**4.5)
    return e/(base(a)+e)
pk=-minimize_scalar(lambda t:-frac(t*ac),bounds=(0.1,10),method='bounded').fun
print('   total cut w_f=0.5 zc=3500: fraction at transition %.6f, peak %.6f'%(ff,pk))
ok(abs(pk-0.0561)<0.0001,'peak fraction is distinct from the fraction at transition')
