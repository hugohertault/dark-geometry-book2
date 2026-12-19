# (c) Hugo Hertault 2026, MIT License
"""Book 2, ch.10 and ch.14: the dark clock with the full CMB.
Likelihood (from the tensions repository, passes/05_mechanisms_mcmc/classlike2.py): CLASS + Planck 2018 plik-lite TTTEEE
+ two low-l TT bins + tau prior + Planck PR4 lensing + DESI DR2 BAO + Pantheon+.
Neutrinos: three degenerate massive species, sum m_nu >= 0 (CLASS cannot take negative masses).
Models: lcdm (6 + sum m_nu); w0wa (8 + sum m_nu, PPF); clock = w0wa restricted to histories where dust + potential is never
phantom, eps = -(1/3) d rho_dark/d ln a >= 0 for a <= 1 (same design points, prior restriction).
Emulator method of mcmc_emu.py (design with CLASS, cubic emulator of chi2, emcee, importance validation).
Usage: python3 b2_ch10_numass_class.py /path/to/continuum-lambda-tensions lcdm|w0wa     (needs /tmp/class_public/class,
       /tmp/planck-lite-py, /tmp/dl data, PR4_DIR); without arguments: checks the stored summary."""
import sys, os, json, itertools, numpy as np
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
here=os.path.dirname(os.path.abspath(__file__)); store=os.path.join(here,'results','ch10_numass_class.json')
NU="N_ur = 0.00441\nN_ncdm = 1\ndeg_ncdm = 3\nm_ncdm = {m}\n"
WAT="Omega_Lambda = 0\nw0_fld = {w0}\nwa_fld = {wa}\nuse_ppf = yes\n"
NAMES={'lcdm':['theta_s100','omega_b','omega_cdm','ln10As','n_s','tau','mnu'],
       'w0wa':['theta_s100','omega_b','omega_cdm','ln10As','n_s','tau','mnu','w0','wa']}
SIG=dict(theta_s100=3e-4,omega_b=1.4e-4,omega_cdm=1.2e-3,ln10As=0.014,n_s=0.0045,tau=0.0075,mnu=0.06,w0=0.07,wa=0.3)
BEST={'lcdm':[1.04190,0.02240,0.1190,3.046,0.967,0.0570,0.04],
      'w0wa':[1.04191,0.02245,0.1195,3.044,0.966,0.0555,0.08,-0.85,-0.50]}
def prior_ok(model,q):
    if q[5]<0.01 or q[6]<0 or q[6]>0.6: return False
    if model=='w0wa' and (q[7]+q[8]>-0.01 or q[7]<-2 or q[7]>0 or q[8]<-3 or q[8]>2): return False
    return True
def clock_ok(q):
    """eps = -(1/3) d(rho_c + rho_DE)/dln a >= 0 on 0.2 <= a <= 1 (rho_c = omega_c a^-3, rho_DE CPL; units of 100^2 km^2/s^2/Mpc^2)."""
    oc,w0,wa=q[2],q[7],q[8]
    # h from theta is not known without CLASS: use the emulated H0 passed in q[-1] when available
    h=q[-1]/100 if len(q)>9 else 0.68
    a=np.linspace(0.2,1,400); ode=h*h-oc-q[1]-q[6]/93.14-4.18e-5
    rde=ode*a**(-3*(1+w0+wa))*np.exp(-3*wa*(1-a)); w=w0+wa*(1-a)
    eps=oc*a**-3+(1+w)*rde
    return bool(np.all(eps>=0))
if len(sys.argv)>2:
    os.makedirs('/tmp/fit',exist_ok=True)
    repo=sys.argv[1]; model=sys.argv[2]
    P5=os.path.join(repo,'passes','05_mechanisms_mcmc'); sys.path.insert(0,P5)
    os.environ.setdefault('PR4_DIR','/tmp/pr4/planckpr4lensing/data_pr4'); os.environ['LENS']='1'
    from multiprocessing import Pool
    import emcee
    BASE0=None
    def _eval(q):
        os.environ['OMP_NUM_THREADS']='1'
        import classlike2 as CL
        global BASE0
        if BASE0 is None: BASE0=CL.BASE.replace("N_ur = 2.0328\nN_ncdm = 1\nm_ncdm = 0.06\n","")
        q=list(map(float,q))
        if not prior_ok(model,q): return None
        CL.BASE=BASE0+NU.format(m=max(q[6],1e-5)/3).replace('{','{{').replace('}','}}')
        extra=WAT.format(w0=q[7],wa=q[8]) if model=='w0wa' else ''
        try: d=CL.chi2(q[:6],ret=True,extra=extra)
        except Exception as e: return None
        if not isinstance(d,dict): return None
        d={k:float(v) for k,v in d.items()}; d['q']=q; return d
    cache=f'/tmp/fit/nu_cache_{model}.jsonl'
    def load(f): return [json.loads(l) for l in open(f)] if os.path.exists(f) else []
    def evaluate(pts,f):
        with Pool(4) as p:
            for d in p.imap_unordered(_eval,[list(x) for x in pts]):
                if d is None or not np.isfinite(d['chi2']) or d['chi2']>1e9: continue
                open(f,'a').write(json.dumps(d)+'\n')
    if len(sys.argv)>3 and sys.argv[3]=='test':
        d=_eval(BEST[model]); print(d); sys.exit()
    names=NAMES[model]; dim=len(names); rng=np.random.default_rng(3)
    x0=np.array(BEST[model]); s0=np.array([SIG[n] for n in names])
    N0=12*dim*dim//2+40; N1=14*dim*dim//2+60
    P=load(cache)
    if len(P)<N0:
        pts=x0+rng.standard_normal((N0-len(P),dim))*s0*1.3; pts[:,6]=np.abs(pts[:,6]); evaluate(pts,cache); P=load(cache)
    from mcmc_emu import Emu
    def build(P,dcut):
        X=np.array([p['q'] for p in P]); c2=np.array([p['chi2'] for p in P]); m=c2<c2.min()+dcut; X,c2=X[m],c2[m]
        nt3=len(list(itertools.combinations_with_replacement(range(dim),3)))
        deg=3 if len(X)>2.5*(1+dim+dim*(dim+1)//2+nt3) else 2
        E=Emu(X,deg); w=1/np.sqrt(1+(c2-c2.min())/10.); Pm=[p for p,mm in zip(P,m) if mm]
        co={k:E.fit(X,np.array([p[k] for p in Pm]),w) for k in ['chi2','H0','S8']}
        res=E(co['chi2'],X)-c2
        return E,co,dict(n=int(len(X)),deg=deg,rms_core=float(res[c2<c2.min()+12].std()))
    def mode_cov(E,co,x):
        from scipy.optimize import minimize
        f=lambda y: float(E(co['chi2'],y)[0]) if prior_ok(model,y) else 1e9
        r=minimize(f,x,method='Nelder-Mead',options=dict(xatol=1e-7,fatol=1e-4,maxfev=20000)); xm=r.x.copy(); xm[6]=max(xm[6],0.03)
        d=dim; h=E.sd*0.05; H=np.zeros((d,d)); g=lambda y: float(E(co['chi2'],y)[0])
        for i in range(d):
            for j in range(d):
                ei=np.eye(d)[i]*h[i]; ej=np.eye(d)[j]*h[j]
                H[i,j]=(g(xm+ei+ej)-g(xm+ei-ej)-g(xm-ei+ej)+g(xm-ei-ej))/(4*h[i]*h[j])
        try: C=np.linalg.inv(H/2.); np.linalg.cholesky(C)
        except Exception: C=np.diag(s0**2)
        return xm,C,float(r.fun)
    E,co,info=build(P,60); xm,C,_=mode_cov(E,co,x0)
    if len(P)<N0+N1:
        L=np.linalg.cholesky(C); pts=xm+(rng.standard_normal((N0+N1-len(P),dim))@L.T)*1.5; pts[:,6]=np.abs(pts[:,6]); evaluate(pts,cache); P=load(cache)
    E,co,info=build(P,45); xm,C,cmin=mode_cov(E,co,xm); print(model,'emulator',info,flush=True)
    out={}
    variants=['lcdm'] if model=='lcdm' else ['w0wa','clock']
    for var in variants:
        def lnp(x):
            if not prior_ok(model,x) or np.any(np.abs((x-E.mu)/E.sd)>4.0): return -np.inf
            if var=='clock' and not clock_ok(list(x)+[float(E(co['H0'],x)[0])]): return -np.inf
            return -0.5*float(E(co['chi2'],x)[0])
        nw=max(4*dim,36); p0=[]
        while len(p0)<nw:
            y=xm+(rng.standard_normal(dim)@np.linalg.cholesky(C).T)*0.3; y[6]=abs(y[6])
            if np.isfinite(lnp(y)): p0.append(y)
        S=emcee.EnsembleSampler(nw,dim,lnp); S.run_mcmc(np.array(p0),15000,progress=False)
        ch=S.get_chain(discard=4000,thin=10,flat=True); lp=S.get_log_prob(discard=4000,thin=10,flat=True)
        idx=rng.choice(len(ch),120,replace=False); vf=f'/tmp/fit/nu_val_{var}.jsonl'
        V=load(vf)
        if len(V)<120: evaluate(ch[idx[len(V):]],vf); V=load(vf)
        Xv=np.array([v['q'] for v in V]); ce=np.array([v['chi2'] for v in V]); cm=E(co['chi2'],Xv)
        lw=-(ce-cm)/2; lw-=lw.max(); w=np.exp(lw); mnu_v=Xv[:,6]
        mnu=ch[:,6]
        H0c=E(co['H0'],ch); c2c=E(co['chi2'],ch)
        np.savez_compressed(f'/tmp/fit/nu_chain_{var}.npz',chain=ch,H0=H0c,chi2=c2c)
        law={}
        if model=='w0wa':
            zg=np.linspace(0,2,201); ag=1/(1+zg)
            def Is(q,H0):
                h=H0/100; ob,oc,mn,w0,wa=q[1],q[2],q[6],q[7],q[8]; onu=mn/93.14; orad=4.18e-5
                ode=h*h-oc-ob-onu-orad; rde=ode*ag**(-3*(1+w0+wa))*np.exp(-3*wa*(1-ag)); w=w0+wa*(1-ag)
                rho=(oc+ob+onu)*ag**-3+orad*ag**-4+rde; p=orad*ag**-4/3+w*rde
                return (rho-3*p)/(10*rho), (oc*ag**-3+rde-3*w*rde)/(10*rho)
            sel=np.random.default_rng(5).choice(len(ch),min(8000,len(ch)),replace=False)
            It=[];Ic=[]
            for i in sel:
                a_,b_=Is(ch[i],H0c[i]); It.append(a_); Ic.append(b_)
            It=np.array(It); Ic=np.array(Ic)
            mono=lambda X: np.all(np.diff(X,axis=1)<=1e-4,axis=1)   # z increasing along the grid: I must not increase with z
            mt,mc=mono(It),mono(Ic); cs=c2c[sel]
            law=dict(frac_total=float(mt.mean()),frac_restricted=float(mc.mean()),chi2min=float(cs.min()),
                     chi2min_total=float(cs[mt].min()) if mt.any() else None,chi2min_restricted=float(cs[mc].min()) if mc.any() else None)
            print(var,'monotonicity',law,flush=True)
        # profile: emulated chi2 minimum with sum m_nu fixed
        from scipy.optimize import minimize
        def prof(m):
            best=1e9
            for k in range(6):
                y0=xm.copy(); y0[6]=m; y0=y0+(0 if k==0 else 0.3)*(rng.standard_normal(dim)@np.linalg.cholesky(C).T); y0[6]=m
                def f(z):
                    y=np.insert(z,6,m)
                    if not prior_ok(model,y) or np.any(np.abs((y-E.mu)/E.sd)>4.0): return 1e9
                    if var=='clock' and not clock_ok(list(y)+[float(E(co['H0'],y)[0])]): return 1e9
                    return float(E(co['chi2'],y)[0])
                r=minimize(f,np.delete(y0,6),method='Nelder-Mead',options=dict(maxfev=8000,xatol=1e-7,fatol=1e-4)); best=min(best,r.fun)
            return best
        pm={str(m):prof(m) for m in (0.0,0.059,0.10,0.15,0.20)}
        out[var]=dict(emu=info,n=int(len(ch)),tau=float(np.max(S.get_autocorr_time(tol=0))),
                      mnu_95=float(np.percentile(mnu,95)),mnu_68=float(np.percentile(mnu,68)),mnu_mean=float(mnu.mean()),
                      mnu_95_reweighted=float(np.sort(mnu_v)[np.searchsorted(np.cumsum(w[np.argsort(mnu_v)])/w.sum(),0.95)]),
                      chi2_min_emu=float(-2*lp.max()),profile=pm,val=dict(n=int(len(V)),ess=float(w.sum()**2/(w**2).sum()),resid_rms=float((ce-cm).std()),resid_mean=float((ce-cm).mean())),
                      H0=[float(E(co['H0'],ch).mean()),float(E(co['H0'],ch).std())],second_law=law,
                      params={n:[float(ch[:,i].mean()),float(ch[:,i].std())] for i,n in enumerate(names)})
        print(var,json.dumps(out[var]),flush=True)
    allr=json.load(open(store)) if os.path.exists(store) else {}
    allr.update(out); os.makedirs(os.path.dirname(store),exist_ok=True); json.dump(allr,open(store,'w'),indent=1)
    sys.exit()
r=json.load(open(store))
for k,v in r.items():
    pr={a:b-min(v['profile'].values()) for a,b in v['profile'].items()}
    print('%-5s sum m_nu < %.3f eV (95%%, reweighted %.3f) | Delta chi2 at 0.059 eV = %.2f (sqrt cost %.1f) | chi2_min %.2f | validation rms %.2f, ESS %.0f/%d | H0 %.2f +- %.2f'%(
        k,v['mnu_95'],v['mnu_95_reweighted'],pr['0.059'],np.sqrt(pr['0.059']),min(v['profile'].values()),v['val']['resid_rms'],v['val']['ess'],v['val']['n'],*v['H0']))
    if v.get('second_law'): print('      monotonicity on 0<z<2: restricted %.0f%%, total %.0f%% of the posterior; stored minima differ by <0.05: %s'%(100*v['second_law']['frac_restricted'],100*v['second_law']['frac_total'],abs(v['second_law']['chi2min_restricted']-v['second_law']['chi2min'])<0.05))
L,K=r['lcdm'],r['clock']; pL={a:b-min(L['profile'].values()) for a,b in L['profile'].items()}; pK={a:b-min(K['profile'].values()) for a,b in K['profile'].items()}
ok(0.055<L['mnu_95']<0.08,'LCDM with CMB spectra and lensing: sum m_nu < %.3f eV, stored emulator quantile'%L['mnu_95'])
ok(L['val']['resid_rms']<0.2 and K['val']['resid_rms']<1.0,'stored rms residuals within thresholds on validation points')
ok(pL['0.059']>3 and pK['0.059']<1.5,'stored profiles: LCDM to CPL with cut, cost at 0.059 eV from %.1f to %.1f'%(pL['0.059'],pK['0.059']))
ok(min(K['profile'].values())-min(L['profile'].values())<-5,'sampled CPL with cut vs LCDM, minimum difference %.1f'%(min(L['profile'].values())-min(K['profile'].values())))
w=r['w0wa'].get('second_law') or {}
if w: ok(w['frac_restricted']>0.5 and abs(w['chi2min_restricted']-w['chi2min'])<0.5,'stored restricted fraction above half, minima differ by <0.5')

free=next(v for key,v in r.items() if key not in ('lcdm','clock'))
ok(abs(min(free['profile'].values())-min(K['profile'].values()))<0.01,
   'the minimum for unrestricted CPL already gives the same profile gain')
