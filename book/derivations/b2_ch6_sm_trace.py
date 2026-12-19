# (c) Hugo Hertault 2026, MIT License
# Book 2, ch.6: the Standard Model in the trace (numbers used in the chapter)
import math
from fractions import Fraction as Fr
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
# --- inputs (PDG 2024, FLAG 2024, Planck 2018) ---
mN=0.9389; mp=0.93827; me=0.000510999; v=246.22; mH=125.10
sig_piN_lat,sig_piN_phen,sig_s=0.0422,0.0591,0.0449     # GeV  (FLAG Nf=2+1; Hoferichter et al. 2015; FLAG Nf=2+1)
h=0.674; Obh2,Och2=0.02237,0.1200; Yp=0.245
Ob,Oc=Obh2/h**2,Och2/h**2; Onu=0.06/93.14/h**2; Orad=4.18e-5/h**2
OL=1-Ob-Oc-Onu-Orad
rho_c=8.0992e-47*h**2   # GeV^4
# 1. one-loop threshold matching: Lambda_3 = Lambda_6^(21/27) (m_c m_b m_t)^(2/27)
b=lambda nf: Fr(11)-Fr(2,3)*nf
e5=b(6)/b(5); e4=e5*b(5)/b(4); e3=e4*b(4)/b(3)
ok(e3==Fr(21,27) and 1-b(4)/b(3)==Fr(2,27) and 1-b(6)/b(5)==Fr(2,23),'Lambda_3 = Lambda_6^(7/9) (m_c m_b m_t)^(2/27)')
# per heavy quark, SVZ: <N|m_Q QbarQ|N> = (2/27)(1 - f_l) m_N
for name,sp in (('lattice',sig_piN_lat),('phenomenology',sig_piN_phen)):
    fl=(sp+sig_s)/mN
    Kv=Fr(2,9)*(1-fl)+fl
    print('   %-14s f_light = %.3f   gluonic (anomaly) share = %.3f   dln m_N/dln v = %.3f'%(name,fl,1-fl,float(Kv)))
fl=(sig_piN_lat+sig_s)/mN
ok(abs(float(Fr(2,9)*(1-fl)+fl)-0.295)<0.003,'dln m_N/dln v = 2/9 (1-f_l) + f_l ~ 0.29-0.31')
# 2. cosmic trace budget today: -T = rho(dust) + 4 rho_Lambda ; radiation 0 ; neutrinos (0.06 eV) non-relativistic today
tr={'vacuum energy':4*OL,'cold dark matter':Oc,'baryons':Ob,'neutrinos':Onu,'radiation':0.0}
tot=sum(tr.values())
for k,x in tr.items(): print('   %-17s %7.3f %%'%(k,100*x/tot))
ne_per_b=1-Yp/2
f_e=ne_per_b*me/mN
fb=Ob/tot
print('   baryonic trace split: gluonic %.2f %%, light-quark masses %.3f %%, electrons %.4f %% of the cosmic trace'%(100*fb*(1-fl)*(1-f_e),100*fb*fl*(1-f_e),100*fb*f_e))
ok(abs(tot-(4*OL+Oc+Ob+Onu))<1e-12 and 0.88<4*OL/tot<0.91,'vacuum energy is ~90% of the cosmic trace today')
# Higgs-generated fraction of the visible trace
print('   light-quark sigma-term share of the nucleon trace: %.1f %% (lattice f_l) / %.1f %% (pheno)'%(100*(fl+f_e),100*((sig_piN_phen+sig_s)/mN+f_e)))
# 3. vacuum energies of the SM against rho_Lambda
rhoL=OL*rho_c
V_EW=mH**2*v**2/8
G2=0.012; b0=9
eps_QCD=b0/32*G2
zp=lambda m,ndof: ndof*m**4/(64*math.pi**2)     # |rho_ZP| ~ n m^4 ln(m^2/mu^2)/(64 pi^2), log set to 1
print('   rho_Lambda = %.2e GeV^4'%rhoL)
for name,x in (('EW vacuum m_H^2 v^2/8',V_EW),('QCD vacuum (9/32)<a G^2/pi>',eps_QCD),('top zero point (12 dof)',zp(172.6,12)),('electron zero point (4 dof)',zp(me,4))):
    print('   %-30s %.2e GeV^4  = %.1e rho_Lambda'%(name,x,x/rhoL))
ok(abs(V_EW-1.19e8)/1.19e8<0.01,'EW vacuum energy 1.19e8 GeV^4')
# 4. a Higgs-portal shift of v by 0.8% (Hertault, The dark clock and the cosmological tensions): change of the EW vacuum energy
print('   dV_EW = 4 (dv/v) V_EW at fixed lambda: %.2e GeV^4 for dv/v = 0.8%%'%(4*0.008*V_EW))
ok(abs(4*0.008*V_EW-3.7e6)/3.7e6<0.05,'agrees with the 3.7e6 GeV^4 of the tensions paper (V = -lambda v^4/4)')
