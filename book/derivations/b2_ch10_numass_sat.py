# (c) Hugo Hertault 2026, MIT License
"""Book 2, ch.10: neutrino masses that follow the trace ratio, m_nu(a) = m_nu0 I(a)/I_0, fitted at the background level.
I(a) = (1 - 3 w_tot)/10 from the background itself (neutrino feedback on I neglected, below 1%). The exchange of energy with
the clock is absorbed in the free dark-energy history (models free/clock) or ignored (lcdm: Lambda + coupled neutrinos).
Likelihood: DESI DR2 BAO + Pantheon+ + Planck 2018 distance priors, from the code of 'Closing the dark clock'
(github.com/hugohertault/dark-clock-closure; pip install -e .; python data/fetch_data.py).
Neutrinos: three degenerate species, Fermi-Dirac; effective mass extended to negative values as in Elbers et al. (2024):
rho_nu(m_eff<0) = 2 rho_nu(0) - rho_nu(|m_eff|). The CMB shift parameter R is evaluated with omega_cb (+ the 0.06 eV offset
of the Planck baseline): the primary CMB fixes the early matter density, the late expansion carries the neutrino mass.
Models (m_eff = today's sum):  lcdm   : h, omega_c, m_eff
         free   : h, omega_c, 4 spline nodes of rho_DE, m_eff (phantom allowed)
         clock  : the same with the dark-clock constraint eps = -(1/3) d rho_dark/d ln a >= 0 (no phantom in dust+potential)
Usage: python3 b2_ch10_numass_fit.py /path/to/dark-clock-closure [model nwalkers nsteps]   (runs one chain)
       python3 b2_ch10_numass_fit.py                                                   (checks the stored summary)"""
import sys, os, json, numpy as np
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
here=os.path.dirname(os.path.abspath(__file__)); store=os.path.join(here,'results','ch10_numass_sat.json')
if len(sys.argv)>1:
    root=sys.argv[1]; sys.path.insert(0,root); os.chdir(root)
    import emcee
    from scipy.integrate import quad
    from closure import likelihood as like
    from closure.trace import SplineDE
    from closure.constants import C, OMG, OB, NEFF
    model=sys.argv[2] if len(sys.argv)>2 else 'lcdm'; NW=int(sys.argv[3]) if len(sys.argv)>3 else 32; NS=int(sys.argv[4]) if len(sys.argv)>4 else 3000
    LNA=np.linspace(np.log(1e-8),0,6000); a=np.exp(LNA)
    # Fermi-Dirac table: rho per species / relativistic value, as a function of y = m a / T_nu0
    F=lambda y: quad(lambda x: x*x*np.sqrt(x*x+y*y)/(np.exp(x)+1),0,60)[0]
    ly=np.linspace(-6,6,481); Ft=np.array([F(np.exp(t)) for t in ly])/F(0)
    def ratio(y):
        y=np.maximum(y,1e-12); return np.where(y<np.exp(ly[0]),1.0,np.where(y>np.exp(ly[-1]),y*Ft[-1]/np.exp(ly[-1]),np.interp(np.log(y),ly,Ft)))
    OREL=OMG*0.2271*NEFF                       # all neutrinos relativistic
    # calibrate T_nu0 so that the non-relativistic limit gives omega_nu = sum m / 93.14 eV
    slope=Ft[-1]/np.exp(ly[-1])                # F(y)/F(0) -> slope * y
    Tnu=OREL*slope/3/(1/93.14)                 # eV, from  OREL * slope * (m/Tnu) = 3 m / 93.14  (per eV of m, 3 species)
    def omnu(meff,Ir):
        r=lambda m: OREL*a**-4*ratio(m*Ir/3*a/Tnu)
        return r(meff) if meff>=0 else 2*r(0.0)-r(-meff)
    ONU06=0.06/93.14
    def H_of(th):
        h,omc,m=th[0],th[1],th[-1]; q=th[2:-1]
        on0=omnu(m,np.ones_like(a)); ode=h**2-omc-OB-OMG-on0[-1]
        if ode<=0: return None,None
        if model=='lcdm': rde=ode*np.ones_like(a); pde=-rde
        else:
            sp=SplineDE(q); rde=ode*np.exp(sp.lnrho(LNA)); pde=-rde-rde*sp.lnrho(LNA,1)/3
        rho=(omc+OB)*a**-3+OMG*a**-4*(1+0.2271*NEFF)+rde; p=OMG*a**-4*(1+0.2271*NEFF)/3+pde
        I=(rho-3*p)/(10*rho); on=omnu(m,I/I[-1])
        H2=(omc+OB)*a**-3+OMG*a**-4+on+rde
        return np.sqrt(H2)/C, omc*a**-3+rde
    def logp(th):
        h,omc,m=th[0],th[1],th[-1]; q=th[2:-1]
        if not (0.5<h<0.9 and 0.06<omc<0.18 and -0.6<m<0.6 and np.all((q>0.01)&(q<6))): return -np.inf
        H,rd=H_of(th)
        if H is None or not np.all(np.isfinite(H)) or not np.all(H>0): return -np.inf
        if model=='clock':
            eps=-np.gradient(rd,LNA)/3
            if np.any(eps[a>0.2]<-1e-9*rd[a>0.2]): return -np.inf
        o=like.observables(LNA,H[:,None],OB,omc+OB+ONU06,om_early=omc+OB)
        c=float(o['cmb'][0]+o['bao'][0]+o['sn'][0])
        return -0.5*c if np.isfinite(c) else -np.inf
    nd=3 if model=='lcdm' else 7
    rng=np.random.default_rng(7)
    p0=[0.68,0.12]+([] if model=='lcdm' else [1,1,1,1])+[0.06]
    p0=np.array(p0)+np.array([0.005,0.002]+([] if model=='lcdm' else [0.05]*4)+[0.02])*rng.standard_normal((NW,nd))
    for i in range(NW):
        while not np.isfinite(logp(p0[i])): p0[i]=np.array([0.68,0.12]+([] if model=='lcdm' else [1,1,1,1])+[0.06])+0.01*rng.standard_normal(nd)
    S=emcee.EnsembleSampler(NW,nd,logp); S.run_mcmc(p0,NS,progress=False)
    ch=S.get_chain(discard=NS//3,thin=5,flat=True); chi=-2*S.get_log_prob(discard=NS//3,thin=5,flat=True)
    m=ch[:,-1]; q=lambda p: float(np.percentile(m,p))
    phys=m>=0.059
    res=dict(n=int(len(ch)),tau_max=float(np.max(S.get_autocorr_time(tol=0))),meff_median=q(50),meff_16=q(16),meff_84=q(84),
             meff_mean=float(m.mean()),meff_std=float(m.std()),chi2min=float(chi.min()),
             chi2min_phys=float(chi[phys].min()) if phys.any() else None,frac_phys=float(phys.mean()),
             sum_95_phys=float(np.percentile(m[m>=0],95)) if (m>=0).sum()>50 else None,
             bestfit=ch[np.argmin(chi)].tolist())
    print(model,json.dumps(res))
    os.makedirs(os.path.dirname(store),exist_ok=True); json.dump(res,open(store.replace('.json','_'+model+'.json'),'w'),indent=1)
    sys.exit()
r={k:json.load(open(store.replace('.json','_'+k+'.json'))) for k in ('lcdm','free','clock') if os.path.exists(store.replace('.json','_'+k+'.json'))}
for k in r: print('%-6s m_eff = %+.3f +%.3f -%.3f eV   chi2min %.2f   P(m_eff>=0.059) = %.2f'%(k,r[k]['meff_median'],r[k]['meff_84']-r[k]['meff_median'],r[k]['meff_median']-r[k]['meff_16'],r[k]['chi2min'],r[k]['frac_phys']))
import numpy as np
z=np.array([0,0.5,1,2,1100.]); a_=1/(1+z); Om,OL=0.31,0.69; Or=9.1e-5
rho=Om*a_**-3+Or*a_**-4+OL; p=Or*a_**-4/3-OL; I=(rho-3*p)/(10*rho)
print('I(z)/I(0) in LCDM: '+'  '.join('z=%g: %.2f'%(zz,ii/I[0]) for zz,ii in zip(z,I)))
F=json.load(open(os.path.join(here,'results','ch10_numass_fit_lcdm.json')))
ten=lambda d: (0.059-d['meff_median'])/((d['meff_84']-d['meff_16'])/2)
cost=lambda d: d['chi2min_phys']-d['chi2min']
if all(k in r for k in ('lcdm','clock')):
    print('constant masses, LCDM: tension %.1f sigma, cost of 0.059 eV %.2f'%(ten(F),cost(F)))
    for k in r: print('m_nu ~ I, %-5s: tension %.1f sigma, cost of 0.059 eV %.2f'%(k,ten(r[k]),cost(r[k])))
    ok(cost(r['lcdm'])<0.5*cost(F),'LCDM with trace-ratio-following masses: the cost of the oscillation minimum falls from %.1f to %.1f'%(cost(F),cost(r['lcdm'])))
    ok(cost(r['clock'])<1.0 and ten(r['clock'])<1.0,'dark clock with trace-ratio-following masses: below 1 sigma (%.1f)'%ten(r['clock']))
    ok(0.3<I[3]/I[0]<0.6,'cosmology at z = 1-2 sees between one third and one half of today\'s mass')
