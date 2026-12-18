# (c) Hugo Hertault 2026, MIT License
# Book 2, ch.12: gauge groups. One-loop running (non-unification in the SM), a-coefficient shares, sin^2 theta_W = 3/8
import math, numpy as np
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
MZ=91.1876; aem=1/127.951; s2w=0.23122; as3=0.1180
a1=(5/3)*aem/(1-s2w); a2=aem/s2w; a3=as3       # GUT-normalised alpha_1
b={'SM':(41/10,-19/6,-7),'MSSM':(33/5,1,-3)}
def run(a,bi,mu): return 1/(1/a-bi/(2*math.pi)*math.log(mu/MZ))
for model in ('SM','MSSM'):
    bs=b[model]
    # mu where alpha1 = alpha2, and alpha3 there
    t12=(1/a1-1/a2)/((bs[0]-bs[1])/(2*math.pi)); mu12=MZ*math.exp(t12)
    i1=1/run(a1,bs[0],mu12); i3=1/run(a3,bs[2],mu12)
    print('   %-4s: alpha1=alpha2 at %.1e GeV, 1/alpha = %.1f ; 1/alpha3 there = %.1f (mismatch %.1f%%)'%(model,mu12,i1,i3,100*abs(i3-i1)/i1))
t12=(1/a1-1/a2)/((b['SM'][0]-b['SM'][1])/(2*math.pi)); mu12=MZ*math.exp(t12)
ok(abs(1/run(a3,-7,mu12)-1/run(a1,41/10,mu12))>3,'SM: the three couplings do not meet at one loop (mismatch of several units in 1/alpha)')
# sin^2 theta_W at unification in SU(5)/SO(10)/spectral action: g1 = g2 with GUT normalisation -> 3/8
ok(abs((3/5)/(1+3/5)-3/8)<1e-12,'sin^2 theta_W = 3/8 at the unification scale')
# a-coefficient shares
aS,aW,aV=1/360,11/720,62/360
aSM=4*aS+45*aW+12*aV
print('   SM a = %.3f: vectors %.0f%%, Weyl fermions %.0f%%, Higgs %.1f%%'%(aSM,100*12*aV/aSM,100*45*aW/aSM,100*4*aS/aSM))
aSU5=34*aS+45*aW+24*aV
ok(aSU5>aSM,'minimal SU(5) above the GUT scale: a = %.2f > a_SM = %.2f (consistent with the a-theorem)'%(aSU5,aSM))
