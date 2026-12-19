# (c) Hugo Hertault 2026, MIT License
# Test of the trace ansatz. Optional directory argument points to the
# radial profiles lattice_runs/radial/*.txt made by b2_ch3_radial.py (both quadratures).
import sys, os, json, math, glob
import numpy as np, sympy as sp
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
res=sys.argv[1] if len(sys.argv)>1 else os.path.join(os.path.dirname(os.path.abspath(__file__)),'lattice_runs','radial')
# 1. Weights: (R-r) = (R^2-r^2)/2R + (R-r)^2/2R ; uniform moments ratio 1/D
r,R=sp.symbols('r R',positive=True)
ok(sp.simplify((R-r)-((R**2-r**2)/(2*R)+(R-r)**2/(2*R)))==0,'(R-r) = conformal weight + (R-r)^2/2R')
for D in range(3,8):
    n=D-1
    a=sp.integrate((R-r)**2/(2*R)*r**(n-1),(r,0,R)); b=sp.integrate((R**2-r**2)/(2*R)*r**(n-1),(r,0,R))
    ok(sp.simplify(a/b-sp.Rational(1,D))==0,'D=%d: uniform moment of the trace weight / conformal = 1/D'%D)
# pointwise ratio bound/conformal = 2R/(R+r): not a constant -> not a constant-coefficient conformally weighted trace term
print('   bound/conformal at r/R = 0, 0.5, 0.9:',[round(2/(1+x),3) for x in (0,0.5,0.9)])
# 2. Lattice test: beta_l(r) = beta_conf + (m^2/E_l^2)/(m^2/E_0^2) (beta_0 - beta_conf), E_l^2 = E_0^2 + l(l+1)/r^2
rows=[]
for m,l in ((0.6,2),(0.6,6),(0.6,10),(0.3,4),(0.3,8)):
    def profile(j):
        tab=np.loadtxt(os.path.join(res,f'{m}_{j}.txt'))
        return tab[tab[:,0]==3]
    base=profile(0); target=profile(l)
    assert base.shape==target.shape==(11,7) and np.allclose(base[:,1],target[:,1])
    for tab in (base,target):
        assert np.allclose(tab[:,4],(tab[:,2]+tab[:,3])/2,atol=2e-14,rtol=0)
    rr=target[:,1]; b=target[:,4]; c=target[:,5]; b0=base[:,4]; Rl=40.5; s=3
    E02=m**2+1/(2*s**2); El2=E02+l*(l+1)/(rr*Rl)**2
    pred=c+(E02/El2)*(b0-c)
    sel=(rr>0.2)&(rr<0.85)
    err=np.abs(pred-b)[sel]/b[sel]
    # null model: no trace rule (beta_l = beta_0)
    err0=np.abs(b0-b)[sel]/b[sel]
    rows.append((m,l,err.mean(),err.max(),err0.mean()))
    print('   m=%.2f mR=%.2f l=%2d : trace rule mean %.2f%% max %.2f%% | ignoring l: mean %.2f%%'%(m,m*Rl,l,100*err.mean(),100*err.max(),100*err0.mean()))
ok(len(rows)==5 and all(rw[2]<rw[4] for rw in rows),'the trace rule beats the l-independent profile in every run')
# 3. f(w) = 1 + (1-(D-1)w)/D for a uniform gas (excitations only, not the vacuum c-number)
for w in (0,1/3,0.1):
    print('   w=%.3f  f = %.4f (D=4)'%(w,1+(1-3*w)/4))
# 4. Massive neutrino relics: f(z) = 1 + (rho-3p)/(4 rho), Fermi-Dirac at T_nu = T_nu0 (1+z)
Tnu0=1.6765e-4  # eV  (T_gamma0 = 2.7255 K, (4/11)^(1/3))
xs=np.linspace(1e-4,60,60000); dx=xs[1]-xs[0]
def f_nu(mnu,z):
    T=Tnu0*(1+z); q=xs*T; E=np.sqrt(q**2+mnu**2); occ=1/(np.exp(xs)+1)
    rho=np.sum(q**2*E*occ)*dx; p=np.sum(q**2*(q**2/(3*E))*occ)*dx
    return 1+(rho-3*p)/(4*rho)
for mnu in (0.05,0.0087,0.0):
    print('   m_nu=%.4f eV : f(z=0)=%.4f  f(z=10)=%.4f  f(z=100)=%.4f  f(z=1100)=%.4f'%(mnu,*(f_nu(mnu,z) for z in (0,10,100,1100))))
ok(abs(f_nu(0.05,0)-1.25)<1e-3 and abs(f_nu(0.0,0)-1.0)<1e-9,'heavy relic today f=5/4, massless f=1')
# redshift where f = 1.125 (half-way) for m = 0.05 eV
zs=np.logspace(0,4,400); fz=np.array([f_nu(0.05,z) for z in zs]); zh=zs[np.argmin(abs(fz-1.125))]
print('   m_nu = 0.05 eV: f = 1.125 (half-way) at z = %.0f'%zh)
