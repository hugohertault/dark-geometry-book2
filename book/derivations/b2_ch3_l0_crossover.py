# (c) Hugo Hertault 2026, MIT License
"""Book 2, ch.3: the l = 0 crossover of the local modular inverse temperature between the conformal profile
(R^2 - r^2)/2R and the bound R - r, as a function of mR. Lattice: free scalar, 3+1, 40 sites in the ball, probe width s,
260 digits (runs in lattice_runs/l0_crossover.json, produced with the lattice code of Book One).
phi(r) = (beta_m - beta_0)/(bound - beta_0), with beta_0 the near-massless lattice profile (m a = 0.001), which removes
the lattice deviation of the massless profile from the conformal one (2-5 %)."""
import json, os, numpy as np
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
runs=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'lattice_runs','l0_crossover.json')))
R=40.5; S={(r['m'],r['s']):r for r in runs}
base=S[(0.001,3.0)]; x=np.array(base['r']); b0=np.array(base['beta']); bd=np.array(base['bound']); c=np.array(base['conformal'])
print('   near-massless momentum lattice profile vs conformal: (beta_0 - conf)/conf from %.3f to %.3f'%(((b0-c)/c).min(),((b0-c)/c).max()))
phi={m:(np.array(S[(m,3.0)]['beta'])-b0)/(bd-b0) for (m,s) in S if s==3.0}
for m in sorted(phi): print('   m a = %.3f  mR = %5.2f  phi(r/R = %.2f ... %.2f) = %s'%(m,m*R,x[0],x[-1],' '.join('%.2f'%v for v in phi[m])))
# 1. the probe trace fraction m^2/(m^2 + 1/2s^2) does not describe the crossover
tf=0.05**2/(0.05**2+1/18); ok(phi[0.05].min()>3*tf,'phi is not the trace fraction of the probe (m a = 0.05: phi >= %.2f, trace fraction %.2f)'%(phi[0.05].min(),tf))
# 2. phi increases towards the edge: restricts increasing single-variable profiles
ok(all(np.all(np.diff(phi[m])>0) for m in (0.02,0.03,0.05,0.075,0.1)),'phi increases towards the edge at fixed m: inconsistent with an increasing function of m(R - r) alone')
# 3. one-parameter form phi = 1 - exp(-c m R^2/(R - r)), c fitted on 2 <= mR <= 8 (m a <= 0.2)
ms=(0.05,0.075,0.1,0.15,0.2); cs=np.arange(0.10,0.30,0.001)
err=[max(np.max(np.abs(1-np.exp(-cc*m*R/(1-x))-phi[m])) for m in ms) for cc in cs]; cb=cs[int(np.argmin(err))]
print('   best c = %.3f, max |error| on phi = %.3f'%(cb,min(err)))
ok(abs(cb-0.165)<0.01 and abs(min(err)-0.060)<0.001,'phi = 1 - exp(-0.164 m R^2/(R - r)) max residual about 0.060, five masses 2.025 to 8.10')
print('   extrapolation to centre (r -> 0): phi = 1 - exp(-c mR): 0.5 at mR = %.1f, 0.9 at mR = %.1f'%(np.log(2)/cb,np.log(10)/cb))
# 4. probe width at m a = 0.3: interpolated s=3 baseline for all widths, indicative only
for s in (2.0,3.0,4.5):
    r=S[(0.3,s)]; xx=np.array(r['r']); p=(np.array(r['beta'])-np.interp(xx,x,b0))/(np.array(r['bound'])-np.interp(xx,x,b0))
    print('   m a = 0.3, s = %.1f: phi at mid-ball = %.3f'%(s,np.interp(0.5,xx,p)))
