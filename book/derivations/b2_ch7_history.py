# (c) Hugo Hertault 2026, MIT License
# Book 2, ch.7: the trace ratio I = (1-3 w_tot)/10 of the Hubble diamond through the thermal history of the Standard Model
# T > 10 MeV: w(T) from Saikawa & Shirai (2018, updated 2024), data file eos_w.dat (lattice QCD + perturbative SM), sampled values below.
# T < 10 MeV: e+e- annihilation computed here with exact Fermi-Dirac statistics and entropy conservation.
import math, numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
SS=[(0.010006565,0.33304697),(0.019949867,0.32325243),(0.050058747,0.30556652),(0.080129086,0.30757047),(0.099801015,0.30318584),
    (0.12046449,0.28677009),(0.14018203,0.26231759),(0.15003888,0.2496846),(0.15975158,0.23948052),(0.17009304,0.23176227),
    (0.17551216,0.22885485),(0.18015976,0.22976594),(0.20001384,0.23616987),(0.25042342,0.2569925),(0.30069687,0.27065923),
    (0.40085301,0.288696),(0.49926361,0.29751076),(0.70127328,0.30766931),(1.0005874,0.31390446),(1.4964209,0.3168149),
    (1.9948489,0.31969703),(2.9990165,0.32426873),(5.0055289,0.3287492),(6.994187,0.33052155),(9.9794121,0.33140701),
    (15.002851,0.33041664),(20.000003,0.32827688),(30.06761,0.32419311),(40.082532,0.32179605),(59.945127,0.3204128),
    (70.122484,0.32046879),(76.239337,0.32080645),(90.120323,0.321768),(100.05182,0.32246156),(120.13761,0.32366446),
    (149.63175,0.32674717),(200.5165,0.33019481),(299.88093,0.33253003),(997.87227,0.33319731),(10004.491,0.33324028)]
I=lambda w:(1-3*w)/10
# --- e+e- annihilation (photons, 3 nu, e+-), instantaneous neutrino decoupling at T_d
me=0.510999e-3
def fd(x,sign):  # rho, p per internal dof in units T^4 for mass/T = x ; sign=+1 fermion
    rho=quad(lambda u: u**2*math.sqrt(u*u+x*x)/(math.exp(math.sqrt(u*u+x*x))+sign),0,60)[0]/(2*math.pi**2)
    p=quad(lambda u: u**4/math.sqrt(u*u+x*x)/(math.exp(math.sqrt(u*u+x*x))+sign),0,60)[0]/(6*math.pi**2)
    return rho,p
def s_e(x):
    r,p=fd(x,1); return 4*(r+p)       # entropy of e+- (4 dof) / T^3
s_gam=2*4*math.pi**2/90               # photon entropy / T^3 = (4/3)(2 pi^2/30)
def state(T, Td=1.5e-3):
    x=me/T; re,pe=fd(x,1); re*=4; pe*=4
    rg=2*math.pi**2/30
    if T>=Td: Tnu=T
    else:
        xd=me/Td
        Tnu=T*((s_gam+s_e(x))/(s_gam+s_e(xd)))**(1/3)
    rn=6*7/8*math.pi**2/30*(Tnu/T)**4
    rho=rg+re+rn; p=rg/3+pe+rn/3
    return p/rho
Ts=np.logspace(math.log10(3e-5),math.log10(1e-2),500)
ws=np.array([state(T) for T in Ts])
k=ws.argmin()
print('   e+e-: w_min = %.4f at T = %.3f MeV (m_e/T = %.2f) -> I_peak = %.4f'%(ws[k],Ts[k]*1e3,me/Ts[k],I(ws[k])))
ok(abs(I(ws[k])-0.0100)<0.0003,'e+e- peak of I = 0.0100 with neutrinos decoupled (photons heated)')
# the same with neutrinos kept at the photon temperature (a cruder approximation, for comparison)
w_same=min((4*fd(me/T,1)[1]+2*math.pi**2/90+6*7/8*math.pi**2/90)/(4*fd(me/T,1)[0]+2*math.pi**2/30+6*7/8*math.pi**2/30) for T in Ts)
print('   neutrinos at the photon temperature: I_peak = %.4f (underestimate)'%I(w_same))
# --- table of the history
wq=min(SS,key=lambda r:r[1]); print('   QCD:  w_min = %.4f at T = %.0f MeV -> I_peak = %.4f'%(wq[1],wq[0]*1e3,I(wq[1])))
ew=[r for r in SS if r[0]>10]; we=min(ew,key=lambda r:r[1]); print('   EW :  w_min = %.4f at T = %.0f GeV -> I_peak = %.4f'%(we[1],we[0],I(we[1])))
lo=[r for r in SS if 0.03<r[0]<0.11]; wl=min(lo,key=lambda r:r[1]); print('   muon/pion shoulder: w = %.4f at T = %.0f MeV -> I = %.4f'%(wl[1],wl[0]*1e3,I(wl[1])))
ok(abs(I(wq[1])-0.0313)<0.0005,'QCD crossover: I_peak = 0.031, about three times the e+e- peak')
# decreases of I (violations of dI/dt >= 0) along decreasing T
seq=[(r[0],I(r[1])) for r in sorted(SS,key=lambda r:-r[0])]+[(T,I(w)) for T,w in sorted(zip(Ts,ws),key=lambda r:-r[0]) if T<0.01]
drops=0; tot=0; prev=seq[0][1]; peak=prev
for T,i in seq[1:]:
    if i<prev: tot+=prev-i
    prev=i
print('   total decrease of I in the radiation era (sum of falls): %.4f'%tot)
# --- the f(w) weight of Chapter 3 for a free species: I_f = f(w_e) * Theta_e / (10 rho_tot), f = 1 + (1-3w)/4
x=me/Ts[k]; re,pe=fd(x,1); we_=pe/re
f=1+(1-3*we_)/4
print('   at the e+e- peak: w(e+-) = %.3f, f = %.3f -> instantaneous multiplier only (no derivative or exchange) = %.4f'%(we_,f,f*I(ws[k])))
# --- the electron-mass coupling of the tensions paper: X = max(0, 3 w_tot), delta(T) = delta* (X/X*)^(1/2)
Orh2,Omh2,zrec=4.15e-5,0.1430,1090
rr=Orh2*(1+zrec)/Omh2; Xstar=3*(rr/3)/(1+rr)
print('   X* = 3 w_tot(z=1090) = %.4f'%Xstar)
ok(abs((1/Xstar)**0.5-2.03)<0.015,'idealized radiation ratio near 2.03 for the matter-radiation background')
for Tm in (1.0,0.8,0.5,0.3,0.2,0.1,0.07,0.05):
    w=state(Tm*1e-3); print('   T = %4.2f MeV: X = %.4f, ratio = %.3f'%(Tm,3*w,(3*w/Xstar)**0.5))
w08=state(0.8e-3); ok(abs((3*w08/Xstar)**0.5-(1/Xstar)**0.5)/(1/Xstar)**0.5<0.01,'at n/p freeze-out (0.8 MeV) the ratio is within 1% of its X = 1 value')

xf=0.243
print('   Alternative X*=0.243: ideal %.4f and at 0.8 MeV %.4f'%(xf**-0.5,(3*w08/xf)**0.5))
ok(abs((3*w08/xf)**0.5-2.0124)<0.0002,'alternative normalization at 0.8 MeV')
