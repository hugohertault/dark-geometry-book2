# (c) Hugo Hertault 2026, MIT License
# Book 2, ch.13: mass relations and coincidences, with a look-elsewhere / description-length test
import math, itertools, numpy as np
from fractions import Fraction as Fr
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
# PDG 2024 lepton pole masses (MeV) and uncertainties
me,mmu,mtau=0.51099895000,105.6583755,1776.93; dtau=0.09; dmu=2.3e-6
Q=lambda a,b,c:(a+b+c)/(math.sqrt(a)+math.sqrt(b)+math.sqrt(c))**2
q=Q(me,mmu,mtau)
dq=abs(Q(me,mmu,mtau+dtau)-q)
print('   Koide Q = %.7f +- %.7f ; Q - 2/3 = %.1e (%.2f sigma)'%(q,dq,q-2/3,(q-2/3)/dq))
# m_tau predicted by Q = 2/3
from scipy.optimize import brentq
mt_pred=brentq(lambda m:Q(me,mmu,m)-2/3,1700,1850)
print('   m_tau(Koide) = %.3f MeV vs %.2f +- %.2f'%(mt_pred,mtau,dtau))
ok(abs(q-2/3)<2*dq,'Koide holds for pole masses within 2 sigma')
# running (MS-bar, one-loop QED): m(mu) = m_pole [1 - (alpha/pi)(1 + 3/2 ln(mu/m))]
al=1/137.036; MZ=91187.6
run=lambda m: m*(1-(al/math.pi)*(1+1.5*math.log(MZ/m)))
qz=Q(run(me),run(mmu),run(mtau)); print('   Q at M_Z (MS-bar, one loop QED) = %.5f'%qz)
ok(abs(qz-2/3)>20*dq,'one-loop running example differs by more than the input pole uncertainty')
# quarks (PDG: MS-bar at 2 GeV for u,d,s; m_c(m_c), m_b(m_b), m_t pole) -- indicative only
mu_,md_,ms_=2.16,4.70,93.5; mc,mb,mt=1273.0,4183.0,172570.0
print('   quarks: Q(u,c,t) = %.3f, Q(d,s,b) = %.3f (not 2/3)'%(Q(mu_,mc,mt),Q(md_,ms_,mb)))
# --- random triples: how often is Q within the observed |Q-2/3| of a 'nice' fraction?
rng=np.random.default_rng(1)
N=2_000_000
l=rng.uniform(np.log(0.1),np.log(1e4),(N,3)); m=np.exp(l)
Qs=m.sum(1)/np.sqrt(m).sum(1)**2
tol=max(abs(q-2/3),dq)
nice=sorted(set(Fr(a,b) for b in range(1,13) for a in range(1,b+1) if Fr(1,3)<Fr(a,b)<=1))
hit=np.zeros(N,bool)
for f in nice: hit|=np.abs(Qs-float(f))<tol
p_any=hit.mean(); p_23=(np.abs(Qs-2/3)<tol).mean()
print('   random log-uniform triples: P(|Q-2/3|<%.1e) = %.1e ; P(near any of %d simple fractions) = %.1e'%(tol,p_23,len(nice),p_any))
# --- m_p/m_e and formulas a/b * pi^p * e^r * 2^s * 3^t with small integers
mpme=1836.15267343; rel=abs(6*math.pi**5/mpme-1)
print('   6 pi^5 = %.4f vs m_p/m_e = %.5f: relative %.1e'%(6*math.pi**5,mpme,rel))
# Standardise the rational coefficient first. Count multiplicities separately.
coef={}
for a in range(1,11):
    for b in range(1,11):
        if math.gcd(a,b)!=1: continue
        for s in range(-4,5):
            for t in range(-3,4):
                q0=Fr(a,b)*Fr(2)**s*Fr(3)**t
                coef[q0]=coef.get(q0,0)+1
tot=sum(coef.values())*13*7; distinct=len(coef)*13*7
hits=[]
for q0,count in coef.items():
    for p in range(-6,7):
        for r in range(-3,4):
            v=float(q0)*math.pi**p*math.e**r
            if abs(v/mpme-1)<=rel: hits.append((q0,p,r,count))
print('   %d strings, %d reduced triples. Hits at least as close as 6 pi^5:'%(tot,distinct),hits)
ok(hits==[(Fr(6),5,0,25)] and distinct==65975 and tot==361179,'only 6 pi^5 after collecting rational factors, 25 spellings')
for n in (tot,distinct):
    print('   heuristic precision-minus-index score for %d: %.3f bits'%(n,math.log2(1/rel)-math.log2(n)))
# Koide: precision on m_tau given m_e, m_mu
bits_k=math.log2(mtau/abs(mt_pred-mtau)) if abs(mt_pred-mtau)>0 else 99
bits_k=min(bits_k,math.log2(mtau/dtau))
print('   Koide: %.1f bits in tau mass at the measurement scale. No trial factor inferred.'%bits_k)
# relations with a reason: Gell-Mann-Okubo and Coleman-Glashow (PDG 2024, MeV)
mN=(938.272+939.565)/2; mL=1115.683; mS=(1189.37+1192.642+1197.449)/3; mX=(1314.86+1321.71)/2
lhs=(mN+mX)/2; rhs=(3*mL+mS)/4; print('   Gell-Mann-Okubo: %.1f vs %.1f MeV (%.2f%%)'%(lhs,rhs,100*abs(lhs-rhs)/rhs))
cg_l=1189.37-1197.449; cg_r=(938.272-939.565)+(1314.86-1321.71); print('   Coleman-Glashow: %.2f vs %.2f MeV'%(cg_l,cg_r))
ok(abs(lhs-rhs)/rhs<0.01 and abs(cg_l-cg_r)<0.2,'GMO to 0.6%, Coleman-Glashow to 0.1 MeV: relations that follow from SU(3) flavour')
# Georgi-Jarlskog double ratio (approximately scale-independent): (m_mu/m_e)/(m_s/m_d) = 9 predicted
msmd=27.23*(1+0.465)/2
print('   GJ double ratio: (m_mu/m_e)/(m_s/m_d) = %.1f (prediction 9); m_s/m_d = %.2f'%((mmu/me)/msmd,msmd))
