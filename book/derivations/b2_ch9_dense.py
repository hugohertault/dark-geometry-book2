# (c) Hugo Hertault 2026, MIT License
# Book 2, ch.9: dense matter. TOV stars with piecewise-polytrope SLy (Read et al. 2009) and stiff variants;
# sign of the trace Theta = eps - 3p, and the trace ratio of a centred diamond,
# I_req(l) = (G/(2 l^3)) Int_{r<l} (l^2 - r^2) Theta dV   (flat diagnostic inspired by the trace identity, Book One; I_star in the text)
import math, numpy as np
from scipy.integrate import solve_ivp
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
c=2.99792458e10; G=6.67430e-8; Msun=1.98847e33
# --- SLy piecewise polytrope (cgs: rho in g/cm^3, p in dyn/cm^2)
crust=[(K*c**2,Gm,r0) for K,Gm,r0 in [(6.80110e-9,1.58425,0.0),(1.06186e-6,1.28733,2.44034e7),(5.32697e1,0.62223,3.78358e11),(3.99874e-8,1.35692,2.62780e12)]]  # Read et al. K in units of p/c^2
def build(core):  # core: list of (Gamma, rho_start) with first anchored by log p1 at rho1
    lp1,G1,G2,G3=core; rho1,rho2=10**14.7,10**15.0
    K5=10**lp1/rho1**G1; K6=10**lp1/rho1**G2; K7=K6*rho2**G2/rho2**G3
    pcs=list(crust)
    # junction crust/core: K4 rho^G4 = K5 rho^G1
    K4,G4,_=crust[3]; rj=(K4/K5)**(1/(G1-G4))
    pcs.append((K5,G1,rj)); pcs.append((K6,G2,rho1)); pcs.append((K7,G3,rho2))
    # energy density continuity: eps = (1+a) rho c^2 + K rho^G/(G-1)
    out=[]; a=0.0
    for i,(K,Gm,r0) in enumerate(pcs):
        if i>0:
            Kp,Gp,_=pcs[i-1]; ap=out[-1][3]
            a=ap+Kp*r0**(Gp-1)/((Gp-1)*c**2)-K*r0**(Gm-1)/((Gm-1)*c**2)
        out.append((K,Gm,r0,a))
    return out
SLY=build((34.384,3.005,2.988,2.851))
def eos_rho(pcs,rho):
    for K,Gm,r0,a in reversed(pcs):
        if rho>=r0:
            p=K*rho**Gm; eps=(1+a)*rho*c**2+K*rho**Gm/(Gm-1); return p,eps
def make_eos(pcs,stiff_eps=None):
    rhos=np.logspace(3,16.2,6000); P=[];E=[]
    for r in rhos:
        p,e=eos_rho(pcs,r); P.append(p);E.append(e)
    P=np.array(P);E=np.array(E)
    if stiff_eps is not None:      # causal continuation c_s^2 = 1 above stiff_eps
        m=E>stiff_eps; p0=np.interp(stiff_eps,E,P); P[m]=p0+(E[m]-stiff_eps)
    lP=np.log(P); return lambda p: np.interp(math.log(p),lP,E)
def tov(eps_of_p,pc):
    # units: r in cm, m in g; integrate in p
    def f(r,y):
        m,p,mt=y
        if p<=1e20: return [0,0,0]
        e=eps_of_p(p)
        dp=-G*(e+p)*(m+4*math.pi*r**3*p/c**2)/(c**2*r*(r-2*G*m/c**2))
        dm=4*math.pi*r**2*e/c**2
        return [dm,dp,0]
    ev=lambda r,y: y[1]-1e21; ev.terminal=True
    r0=1.0; e0=eps_of_p(pc)
    sol=solve_ivp(f,[r0,4e6],[4/3*math.pi*r0**3*e0/c**2,pc,0],events=ev,max_step=2e3,rtol=1e-8,atol=[1e10,1e15,1])
    r=sol.t; m=sol.y[0]; p=sol.y[1]; e=np.array([eps_of_p(max(x,1.1e21)) for x in p])
    return r,m,p,e
def analyse(eps_of_p,pc):
    r,m,p,e=tov(eps_of_p,pc); R=r[-1]; M=m[-1]
    Th=e-3*p                                   # erg/cm^3
    # I_req(l) = (G/(2 l^3 c^4)) Int_0^min(l,R) (l^2-r^2) Theta 4 pi r^2 dr
    ls=np.linspace(0.02*R,3*R,300); Ireq=[]
    for l in ls:
        mm=r<=l; rr=r[mm]; th=Th[mm]
        Ireq.append(G/(2*l**3*c**4)*np.trapezoid((l*l-rr*rr)*th*4*math.pi*rr**2,rr))
    Ireq=np.array(Ireq)
    return M/Msun,R/1e5,G*M/(c**2*R),Th[0]/e[0],p[0]/e[0],Ireq.max(),ls[Ireq.argmax()]/R
# --- validation: SLy maximum mass and R(1.4)
sly=make_eos(SLY)
pcs=np.logspace(34.2,36.6,40); res=[analyse(sly,pc) for pc in pcs]
Ms=np.array([x[0] for x in res]); k=Ms.argmax()
R14=np.interp(1.4,Ms[:k+1],[x[1] for x in res[:k+1]])
print('   SLy: M_max = %.2f Msun, R(1.4) = %.1f km'%(Ms[k],R14))
ok(abs(Ms[k]-2.05)<0.08 and abs(R14-11.7)<0.4,'SLy piecewise polytrope reproduces M_max ~ 2.05, R_1.4 ~ 11.7 km')
print('   SLy stars:   M      R     C=GM/Rc^2  Theta_c/eps_c  p_c/eps_c  max I_req (at l/R)')
for x in res[::6]+[res[k]]:
    if x[0]<=Ms[k]+1e-9: print('             %.2f  %5.1f   %.3f      %+.3f        %.3f      %.4f (%.2f)'%x)
smax=res[k]
# --- stiff variant: c_s^2 = 1 above 2 n_s (eps ~ 300 MeV/fm^3)
MeVfm3=1.602176634e33
stf=make_eos(SLY,stiff_eps=300*MeVfm3)
res2=[analyse(stf,pc) for pc in np.logspace(34.2,36.4,40)]
M2=np.array([x[0] for x in res2]); k2=M2.argmax(); s2=res2[k2]
print('   causal-stiff above 300 MeV/fm^3: M_max = %.2f, C = %.3f, Theta_c/eps_c = %+.3f, max I_req = %.4f'%(s2[0],s2[2],s2[3],s2[5]))
ok(s2[3]<0,'maximally stiff cores have Theta < 0 at the centre (p > eps/3)')
# --- bounds
ok(max(x[5] for x in res+res2)<2/9,'80 sampled stars: max I_req < 2/9 (Buchdahl bound on G m/l)')
print('   uniform-density bound (sqrt5/9) C <= 4 sqrt5/81 = %.4f (Buchdahl); largest I_req found = %.4f'%(4*math.sqrt(5)/81,max(x[5] for x in res+res2)))
ok(max(x[5] for x in res+res2)<0.1,'max flat diagnostic below 1/10 in the 80 samples')
# constant density, dropping pressure: I_req(R) = C/5, maximum outside
R=1.0; Cc=0.3; rho=3*Cc/(4*math.pi*R**3)   # G=1 units, M = C R
ls=np.linspace(0.05,3,2000)
Iu=[ (1/(2*l**3))*( (l*l*min(l,R)**3/3 - min(l,R)**5/5)*4*math.pi*rho ) for l in ls]
ok(abs(max(Iu)-math.sqrt(5)/9*Cc)<1e-4 and abs(ls[int(np.argmax(Iu))]-math.sqrt(9/5))<0.01,'uniform pressure-free envelope: max I_req = (sqrt5/9) C at l = (9/5)^(1/2) R')

from scipy.optimize import brentq
pc0=10**brentq(lambda logp: sly(10**logp)-3*10**logp,35,36.2)
at=analyse(sly,pc0)
def cs2(pc):
    gam=next(g for K,g,r0,_ in reversed(SLY) if pc>=K*r0**g)
    return gam*pc/(pc+sly(pc))
print('   first central sign change in core range: M=%.8f, R=%.5f km, cs2=%.6f'%(at[0],at[1],cs2(pc0)))
print('   SLy sampled mass maximum: M=%.6f, cs2=%.6f'%(Ms[k],cs2(pcs[k])))
print('   stiff sampled mass maximum: M=%.6f, R=%.5f km, pc/epsc=%.6f'% (s2[0],s2[1],s2[4]))
ok(1.93<at[0]<1.95 and cs2(pc0)<1 and cs2(pcs[k])>1,'central sign reversal precedes acausal sampled SLy maximum')
