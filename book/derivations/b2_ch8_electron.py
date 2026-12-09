# Book 2, ch.8: the electron mass that follows the saturation (checks and new robustness tests)
import math, numpy as np
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
h=0.674; Ogh2=2.47e-5; Onu1=Ogh2*7/8*(4/11)**(4/3)*3.044/3   # one massless neutrino species
Omh2=0.1430; Obh2=0.0224
Om=Omh2/h**2; Ob=Obh2/h**2; Oc=Om-Ob
# 1. X = max(0, 3 w_tot) = max(0, 1 - 10 I): the coupling switches off when I reaches its matter-era value 1/10
w=np.linspace(-1,1/3,7); ok(np.allclose(np.maximum(0,3*w),np.maximum(0,1-10*(1-3*w)/10)),'X = max(0, 1 - 10 I)')
# 2. switch-off redshift: rho_rad/3 = rho_Lambda  (massive non-relativistic neutrinos only add to the denominator)
def zoff(nmassless):
    Or=(Ogh2+nmassless*Onu1)/h**2; OL=1-Om-Or
    return (3*OL/Or)**0.25-1
for n in (3,1,0): print('   %d massless neutrinos: z_off = %.2f'%(n,zoff(n)))
ok(abs(zoff(3)-11.3)<0.15,'z_off = 11.3 with three massless neutrinos (as in the article)')
# 3. profile delta/delta* = (X/X*)^(1/2), with 3 massless neutrinos, matter + radiation + Lambda
Or=(Ogh2+3*Onu1)/h**2; OL=1-Om-Or
def X(z):
    a=1/(1+z); rr,rm=Or/a**4,Om/a**3; return max(0,3*(rr/3-OL)/(rr+rm+OL))
Xs=X(1090); print('   X* = X(1090) = %.4f'%Xs)
for z in (11.3,12,15,20,30,50,100,300,1090,1e4,1e6):
    print('   z = %8.1f  delta/delta* = %.3f'%(z,(X(z)/Xs)**0.5))
d15=(X(15)/Xs)**0.5; d20=(X(20)/Xs)**0.5
print('   21-cm hyperfine frequency ~ m_e^2: shift 2 delta = %.2f delta* at z=15, %.2f delta* at z=20'%(2*d15,2*d20))
# 4. second law and early dark energy: total law vs law for the dark sector only (EDE counted in the dark sector)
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
