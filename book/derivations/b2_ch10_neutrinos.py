# (c) Hugo Hertault 2026, MIT License
# Book 2, ch.10: neutrinos and the clock
import math, numpy as np
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
h=0.674; dm21,dm31=7.42e-5,2.51e-3     # eV^2 (NuFIT 5.x)
# 1. minimal sums
m2,m3=math.sqrt(dm21),math.sqrt(dm31); S_NO=m2+m3
S_IO=math.sqrt(dm31)+math.sqrt(dm31+dm21)
print('   minimal sum: NO %.4f eV, IO %.4f eV'%(S_NO,S_IO)); ok(abs(S_NO-0.0587)<0.001 and abs(S_IO-0.100)<0.002,'oscillation minima 0.059 / 0.100 eV')
# 2. matter deficit implied by an effective mass m_eff when the true sum is m_true: Delta omega = (m_eff - m_true)/93.14 eV
wcb=0.1424-0.0224+0.0224   # omega_cb ~ 0.142 (Planck: omega_c + omega_b)
wcb=0.1200+0.0224
for meff in (-0.103,-0.132,-0.193):
    dw=(meff-S_NO)/93.14
    print('   m_eff = %+.3f eV: Delta omega = %.2e  = %.1f %% of omega_cb'%(meff,dw,100*dw/wcb))
# energy that the potential must absorb if the dust is destroyed around z ~ 1 (fraction of rho_Lambda today)
wL=0.685*h**2
for meff in (-0.132,):
    dw=(meff-S_NO)/93.14
    for z in (0.5,1.0,2.0):
        print('   destroyed at z=%.1f: Delta V = %.3f omega = %.1f %% of rho_Lambda'%(z,abs(dw)*(1+z)**3,100*abs(dw)*(1+z)**3/wL))
# 3. monotonicity: a rising potential that destroys dust lowers w_tot (dark sector pressure -V) -> I rises; dust dilution
#    total dark density obeys d(eps+V)/dt = -3H eps -> w_dark = -V/(eps+V) >= -1 (no phantom in the total)
eps,V=np.linspace(0,1,5),0.7; ok(np.all(-V/(eps+V)>=-1),'w_dark = -V/(eps+V) >= -1 for eps >= 0: no phantom whatever V does')
# 4. neutrinos becoming non-relativistic: w_nu falls 1/3 -> 0 monotonically (no annihilation): d w_tot from neutrinos <= 0
from scipy.integrate import quad
def w_nu(x):  # x = m/T_nu, Fermi-Dirac frozen distribution
    rho=quad(lambda u: u*u*math.sqrt(u*u+x*x)/(math.exp(u)+1),0,60)[0]
    p=quad(lambda u: u**4/math.sqrt(u*u+x*x)/(math.exp(u)+1),0,60)[0]/3
    return p/rho
xs=np.logspace(-2,2,60); ws=[w_nu(x) for x in xs]
ok(np.all(np.diff(ws)<=1e-12),'w_nu decreases monotonically as neutrinos cool: no violation of monotonicity')
Tnu0=1.6765e-4  # eV
for m in (0.0086,0.0501):
    z=np.logspace(0,4,400); wz=[w_nu(m/(Tnu0*(1+zz))) for zz in z]
    zhalf=np.interp(1/6,wz,z)
    print('   m = %.1f meV: w_nu = 1/6 at z = %.0f'%(m*1e3,zhalf))
# 5. zero-point energies: variation delta of a mass changes rho_vac by ~ n m^4 delta/(8 pi^2) per ... (article: m_e^4 delta/(4 pi^2) for Dirac)
rhoL=0.685*8.0992e-11*h**2   # eV^4
me=0.511e6
cases=[('electron (Dirac)',me,1/(4*math.pi**2)),('nu_3, Majorana (2 states)',m3,1/(8*math.pi**2)),('nu_3, Dirac (4 states)',m3,1/(4*math.pi**2))]
for name,m,cf in cases:
    per=m**4*cf
    print('   %-26s Delta rho/delta = %.1e eV^4 = %.1e rho_Lambda ; delta for Delta rho = rho_Lambda: %.1e'%(name,per,per/rhoL,rhoL/per))
ok(rhoL/(m3**4/(8*math.pi**2))>1e-5,'a clock coupling to neutrino masses costs rho_Lambda only for delta ~ 1e-4 (electron: 1e-33)')
# 6. coincidence: rho_Lambda^(1/4) vs neutrino masses
print('   rho_Lambda^(1/4) = %.2f meV ; sqrt(dm21) = %.1f meV ; sqrt(dm31) = %.1f meV'%(rhoL**0.25*1e3,m2*1e3,m3*1e3))
