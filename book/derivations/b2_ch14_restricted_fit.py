"""Book 2, ch.14: the second law restricted to the dark sector against DESI DR2 + Pantheon+ + Planck distance priors.
Uses the free dark-energy reconstruction (4 spline nodes) and the chain of the companion code of 'Closing the dark clock',
github.com/hugohertault/dark-clock-closure (pip install -e .; python data/fetch_data.py;
python analyses/02_second_law/mcmc.py 40 3000). Usage: python3 b2_ch14_restricted_fit.py /path/to/dark-clock-closure
Without the path, prints the stored summary results/ch14_restricted_second_law.json.
Dark-sector saturation: I_clock = Theta_dark/(10 rho_tot), Theta_dark = omega_c a^-3 + rho_DE - 3 p_DE (dust + potential,
independent of how the exchange splits them)."""
import sys, os, json, numpy as np
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
here=os.path.dirname(os.path.abspath(__file__)); store=os.path.join(here,'results','ch14_restricted_second_law.json')
CHI2_LCDM=1422.03   # reference LCDM chi2 of the same likelihood (dark-clock-closure README)
if len(sys.argv)>1:
    root=sys.argv[1]; sys.path.insert(0,root); os.chdir(root)
    from closure.trace import SplineDE
    from closure.constants import OB, OMR
    d=np.load('results/second_law_chain.npz'); ch=d['chain']; chi=-2*d['logp']
    ZG=np.linspace(0,3.0,301); x=-np.log1p(ZG); TOL=1e-4
    def curves(s):
        h,omc,q=s[0],s[1],s[2:]; sp=SplineDE(q); ode=h**2-omc-OB-OMR
        rde=ode*np.exp(sp.lnrho(x)); pde=-rde-rde*sp.lnrho(x,1)/3
        rc=omc*(1+ZG)**3; rb=OB*(1+ZG)**3; rr=OMR*(1+ZG)**4; rho=rc+rb+rr+rde
        return (rho-3*(rr/3+pde))/(10*rho), (rc+rde-3*pde)/(10*rho)
    I=np.empty((len(ch),301)); Ic=np.empty_like(I)
    for k,s in enumerate(ch): I[k],Ic[k]=curves(s)
    mono=lambda A,zm: np.all(np.diff(A[:,ZG<=zm],axis=1)<=TOL,axis=1)
    out={}
    for nm,A in (('total',I),('dark',Ic)):
        for zm in (2.0,3.0):
            m=mono(A,zm); out[f'{nm}_frac_z<={zm}']=float(m.mean())
            if zm==2.0: out[f'{nm}_chi2min_monotone']=float(chi[m].min())
    out['chi2min']=float(chi.min()); sel=ZG<=2.0
    out['dark_median_max_rel_drop']=float(np.median(np.max(np.diff(Ic[:,sel],axis=1),axis=1)/Ic[:,0]))
    out['dark_violation_z_median']=float(np.median(ZG[np.argmax(np.diff(Ic[:,sel],axis=1),axis=1)]))
    json.dump(out,open(store,'w'),indent=1)
out=json.load(open(store)); print(json.dumps(out,indent=1))
print('   cost of the restricted law: Delta chi2 = %.2f ; monotone histories vs LCDM: Delta chi2 = %.1f'%(out['dark_chi2min_monotone']-out['chi2min'],out['dark_chi2min_monotone']-CHI2_LCDM))
ok(out['dark_chi2min_monotone']-out['chi2min']<0.5,'the restricted second law costs less than 0.5 in chi2 on 0 < z < 2')
ok(out['dark_chi2min_monotone']-CHI2_LCDM<-10,'histories obeying it keep the preference over LCDM (Delta chi2 < -10)')
