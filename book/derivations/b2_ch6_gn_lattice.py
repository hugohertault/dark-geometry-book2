# (c) Hugo Hertault 2026, MIT License
"""Book 2, ch.6: the Gross-Neveu baryon at N = infinity on a lattice, Gaussian part of the modular energy of an interval.
Staggered fermion (real gauge), H = 1/2 (S + S^+) + sigma_n (-1)^n, a = 1. Vacuum: sigma = m. The entanglement Hamiltonian of an
interval of 2R sites is computed in multiprecision from P_- = (1 - H G)/2, G = (H^2)^(-1/2) (kernel 1/sqrt(cos^2 k + m^2)),
h = log((1-C_A)/C_A) (eigenvalues down to 1e-98 at mR = 6 need 200 digits).
States: (i) a free particle at rest (Gaussian packet on the k = pi/2 branch, positive-energy projection);
(ii) the DHN baryon per flavour, Delta C = sea(sigma_B) + nu |b><b| - C_vac, sigma_B the continuum profile.
Delta K_G = Tr(h Delta C_A) is compared with 2 pi sum (R - r) e_n, e_n the local energy density of the frozen vacuum Hamiltonian.
Usage: python3 b2_ch6_gn_lattice.py --run [m R dps L]   (default 0.1 60 200 1400, about 10 min);  without --run: stored results."""
import sys, os, json, numpy as np
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
here=os.path.dirname(os.path.abspath(__file__)); store=os.path.join(here,'lattice_runs','gn_baryon.json')
def hvac(m,R,dps):
    import mpmath as mp
    mp.mp.dps=dps; M=mp.mpf(m); g={}
    for d in range(0,2*R+3,2):
        g[d]=mp.quad(lambda k: mp.cos(k*d)/mp.sqrt(mp.cos(k)**2+M**2),mp.linspace(0,mp.pi,max(8,d//2+2)))/mp.pi
    G=lambda i,j: g.get(abs(i-j),mp.mpf(0)) if (i-j)%2==0 else mp.mpf(0)
    Hm=lambda i,j: (mp.mpf(1)/2 if abs(i-j)==1 else 0)+(M*(-1)**i if i==j else 0)
    n=2*R; C=mp.matrix(n,n)
    for a in range(n):
        for b in range(n):
            C[a,b]=((1 if a==b else 0)-sum(Hm(a,l)*G(l,b) for l in (a-1,a,a+1)))/2
    w,U=mp.eigsy(C); hm=U*mp.diag([mp.log((1-x)/x) for x in w])*U.T
    return np.array([[float(hm[i,j]) for j in range(n)] for i in range(n)]),float(min(min(w),1-max(w)))
def Hreal(mass):
    L=len(mass); H=np.diag(mass*(-1.0)**np.arange(L)); i=np.arange(L-1); H[i,i+1]=H[i+1,i]=0.5; return H
def local(H,dC):
    L=len(H); e=np.diag(H)*np.diag(dC); i=np.arange(L-1); b=H[i,i+1]*(dC[i,i+1]+dC[i+1,i]); e=e.copy(); e[:-1]+=b/2; e[1:]+=b/2; return e
def run(m,R,dps,L):
    h,wmin=hvac(m,R,dps); c0=L//2; c0+=c0%2; A=np.arange(c0-R,c0+R); x=A-(c0-0.5); r=np.abs(x); ws=R-r
    H0=Hreal(np.full(L,m)); E0,V0=np.linalg.eigh(H0); C0=V0[:,E0<0]@V0[:,E0<0].T
    Ginv=-np.mean(np.diag(C0)[L//4:3*L//4]*(-1.0)**np.arange(L//4,3*L//4))/m
    sat=lambda dC: float(np.sum(h*dC[np.ix_(A,A)])/(2*np.pi*np.sum(ws*local(H0,dC)[A])))
    res=dict(m=m,R=R,dps=dps,L=L,min_eig=wmin,inv_Ng2=Ginv,free=[],baryon=[])
    Pp=V0[:,E0>0]@V0[:,E0>0].T
    for r0f in (0.0,0.3,0.5):
        n0=int(c0+r0f*R); phi=np.exp(-((np.arange(L)-n0)/(1.4/m))**2)*np.cos(np.pi*np.arange(L)/2); psi=Pp@phi; psi/=np.linalg.norm(psi)
        res['free'].append(dict(r0=r0f,E_over_m=float(psi@H0@psi/m),sat=sat(np.outer(psi,psi)),leak=float(1-np.sum(psi[A]**2))))
    for nu in (0.25,0.5,0.75):
        for r0f in (0.0,0.3):
            y=np.sin(np.pi*nu/2); k=np.arctanh(y)/2; X=np.arange(L)-(c0-0.5+r0f*R)
            sig=m*(1+y*np.tanh(y*m*X-k)-y*np.tanh(y*m*X+k)); H=Hreal(sig); E,V=np.linalg.eigh(H)
            ib=[i for i in np.where(np.abs(E)<0.999*m)[0] if E[i]>0][0]; b=V[:,ib]
            sea=V[:,E<0]@V[:,E<0].T-C0; val=nu*np.outer(b,b); tot=sea+val; MB=2*m*y/np.pi
            Efr=float(np.sum(H0*tot)); Ecoll=Ginv*float(np.sum((sig-m)**2))/2
            res['baryon'].append(dict(nu=nu,r0=r0f,omega_over_m=float(E[ib]/m),cos_theta=float(np.cos(np.pi*nu/2)),
                E_frozen_over_MB=Efr/MB,identity=(Efr-Ecoll)/MB,E_sea_over_MB=float(np.sum(H0*sea))/MB,E_val_over_MB=float(np.sum(H0*val))/MB,
                Ecoll_over_MB=Ecoll/MB,sat_total=sat(tot),sat_sea=sat(sea),sat_val=sat(val),
                K_over_2pi_Rr0_MB=float(np.sum(h*tot[np.ix_(A,A)])/(2*np.pi*(R-r0f*R)*MB))))
    return res
if '--run' in sys.argv:
    a=[x for x in sys.argv[1:] if x!='--run']; m,R,dps,L=(float(a[0]),int(a[1]),int(a[2]),int(a[3])) if a else (0.1,60,200,1400)
    res=run(m,R,dps,L); allr=json.load(open(store)) if os.path.exists(store) else {}
    allr[f'mR{m*R:.0f}']=res; os.makedirs(os.path.dirname(store),exist_ok=True); json.dump(allr,open(store,'w'),indent=1)
allr=json.load(open(store))
for key,res in allr.items():
    print('%s: m = %.2f, R = %d sites, %d digits, smallest eigenvalue %.1e, 1/(N g^2) = %.3f'%(key,res['m'],res['R'],res['dps'],res['min_eig'],res['inv_Ng2']))
    for f in res['free']: print('   free particle r0/R=%.1f E/m=%.3f  Delta K / sat = %.3f  (leak %.0e)'%(f['r0'],f['E_over_m'],f['sat'],f['leak']))
    for b in res['baryon']: print('   nu=%.2f r0/R=%.1f  omega/m=%.3f (cos=%.3f)  identity %.4f | sat: total %.3f  sea %.3f  valence %.3f | E_sea %.3f E_val %.3f E_coll %.3f (units M_B)'%(b['nu'],b['r0'],b['omega_over_m'],b['cos_theta'],b['identity'],b['sat_total'],b['sat_sea'],b['sat_val'],b['E_sea_over_MB'],b['E_val_over_MB'],b['Ecoll_over_MB']))
res=allr[max(allr,key=lambda k: allr[k]['R']*allr[k]['m'])]; B=res['baryon']
ok(all(abs(b['omega_over_m']-b['cos_theta'])<0.01 for b in B),'DHN bound state at omega = m cos(pi nu/2) on the lattice')
ok(all(abs(b['identity']-1)<0.01 for b in B),'identity E_frozen - int (sigma-m)^2/2g^2 = M_B, to 1% with the lattice cutoff')
ok(all(abs(f['sat']-1)<0.05 for f in res['free'] if f['r0']>0),'free particle at rest: Delta K = 2 pi (R - r) E within 5% (1+1 fermion)')
ok(all(abs(b['sat_val']-1)<0.04 for b in B),'valence part of the baryon saturates the bound (within 4%)')
sea=[b['sat_sea'] for b in B if b['r0']==0]; ok(np.ptp(sea)<0.06 and max(sea)<0.85,'sea part: %.2f of the tangent-wedge weight at the centre, independent of the binding'%np.mean(sea))
# consequence: if the collective part carries the weight of the sea it cancels (required: the log-divergent parts must cancel,
# since Delta S <= Delta K <= Delta K_wedge are finite), the baryon weight is 1 + (1 - alpha)(E_val - M_B)/M_B of the tangent-wedge weight
for b in B:
    if b['r0']==0:
        al=b['sat_sea']; f=b['E_val_over_MB']*b['sat_val']+al*(1-b['E_val_over_MB'])
        print('   nu=%.2f: baryon weight with the collective part at the weight of the sea = %.3f of the tangent-wedge weight'%(b['nu'],f))
