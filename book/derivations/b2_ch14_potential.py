# (c) Hugo Hertault 2026, MIT License
# Book 2, ch.14: the clock potential. Benchmark cosine (dark clock paper), monotonicity, hidden theta-term mechanism
import numpy as np, math
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
Ob=0.0493; Or=9.1e-5; V0=0.38; f=0.39; th=-1.38      # units: H0 = 1, rho_crit0 = 1 (8 pi G/3 = 1)
V=lambda t: V0*(1+math.cos(t/f+th)); dV=lambda t: -V0/f*math.sin(t/f+th)
def run(C,tend=None):
    a0=1e-6; t0=a0**2/(2*math.sqrt(Or))
    def rhs(t,y):
        a,eps=y; H=math.sqrt(Ob/a**3+Or/a**4+eps+V(t)); return [a*H,-3*H*eps-dV(t)]
    if tend is None:
        ev=lambda t,y: y[0]-1; ev.terminal=True
        s=solve_ivp(rhs,[t0,5],[a0,C/a0**3],events=ev,rtol=1e-9,atol=1e-30,max_step=0.01)
        a,eps=s.y[:,-1]; return Ob+Or+eps+V(s.t[-1])-1
    return solve_ivp(rhs,[t0,tend],[a0,C/a0**3],rtol=1e-9,atol=1e-30,max_step=0.005,dense_output=True)
C=brentq(run,0.15,0.5)
s=run(C,tend=12.0)
# today: a = 1
ts=np.linspace(0.05,3.0,6000); A=np.array([s.sol(t)[0] for t in ts]); t_now=np.interp(1.0,A,ts)
a,eps=s.sol(t_now); print('   benchmark: age %.3f/H0, Omega_eps = %.3f, V = %.3f (rho_c units), V peak at z = %.2f'%(t_now,eps,V(t_now),1/np.interp(((-th)%(2*math.pi))*f,ts,A)-1))
def law_ok(t):
    a,eps=s.sol(t); rho=Ob/a**3+Or/a**4+eps+V(t); H=math.sqrt(rho); w=(Or/a**4/3-V(t))/rho
    return dV(t) >= -H*(w*eps+4*(1+w)*V(t)), 1/a-1
t1=np.linspace(0.5,1.95,3000); bad=[t for t in t1 if not law_ok(t)[0]]
zfirst=1/s.sol(min(bad))[0]-1; a_end=s.sol(max(bad))[0]
print('   grid estimate: restricted monotonicity first violated at z = %.3f; first window closes at a = %.2f (near minimum of V, t = %.2f/H0)'%(zfirst,a_end,max(bad)))
ok(0<zfirst<0.1,'benchmark first violates restricted monotonicity near z=0.03')
# asymptotic de Sitter: bound -> Vdot >= -3 H eps (eps -> 0): instantaneous rate only for isolated clock
eps_s,Vs=1e-3,0.7; rho=eps_s+Vs; w=-Vs/rho
rhs=-(w*eps_s+4*(1+w)*Vs); ok(abs(rhs-(-3*eps_s))/(3*eps_s)<0.01,'late de Sitter: the bound becomes Vdot >= -3 H eps (instantaneous isolated-clock limit)')
# hidden confining sector: V0 = chi_h, 1/f = lambda
h=0.674; H0s=h*100/3.0857e19   # s^-1
rhoc_eV4=8.0992e-11*h**2
Lh=(V0*rhoc_eV4)**0.25; lam=H0s/f
print('   hidden sector: chi_h^(1/4) = %.2f meV ; lambda = 1/f = %.1e s^-1 = %.1e GeV ; period 2 pi f = %.0f Gyr'%(Lh*1e3,lam,lam*6.582e-25,2*math.pi*f/H0s/3.156e16))
ok(lam/2.9e-39>1e20,'the illustrative hidden rate exceeds the conditional QCD rate of Ch.11 by more than 1e20')

# after the minimum V rises; the exchange eps' + 3H eps = -V' drains the dust, which turns negative (w_dark < -1)
Gyr=1/H0s/3.156e16
tz=brentq(lambda t: s.sol(t)[1],1.9,2.4); print('   dust density crosses zero at t = %.2f/H0 (a = %.2f), %.0f Gyr from now'%(tz,s.sol(tz)[0],(tz-t_now)*Gyr))
ok(1.9<tz<2.4,'formal continuation reaches zero dust density after first minimum')
# every later decline violates the law again (windows over 12/H0)
tl=np.linspace(0.5,12,23000); st=np.array([law_ok(t)[0] for t in tl]); n=int(np.sum(st[1:]<st[:-1]))
print('   number of separate violation windows up to t = 12/H0: %d'%n); ok(n>=4,'multiple windows in formal continuation beyond zero dust')
# total law dw/dt <= 0 over the first decline
def wtot(t):
    a,eps=s.sol(t); rho=Ob/a**3+Or/a**4+eps+V(t); return (Or/a**4/3-V(t))/rho
W=np.array([wtot(t) for t in t1]); dW=np.gradient(W,t1); tw=t1[(dW>0)&(t1>0.3)]
print('   grid estimate: total law (dw/dt <= 0) first violated at z = %.3f'%(1/s.sol(tw.min())[0]-1)); ok(abs(1/s.sol(tw.min())[0]-1-zfirst)<0.05,'total law violated from nearly the same redshift')

def margin(t):
    a,d=s.sol(t); rho=Ob/a**3+Or/a**4+d+V(t); w=(Or/a**4/3-V(t))/rho
    return dV(t)+math.sqrt(rho)*(w*d+4*(1+w)*V(t))
def dwtot(t):
    a,d=s.sol(t); rho=Ob/a**3+Or/a**4+d+V(t); H=math.sqrt(rho); w=wtot(t)
    return (-4*H*Or/a**4/3-dV(t))/rho+3*H*w*(1+w)
u=brentq(margin,0.8,1.1); v=brentq(margin,1.4,1.9)
r=brentq(dwtot,0.8,1.1); m=(math.pi-th)*f
print('   restricted z=%.7f; total z=%.7f; recovery a=%.7f t=%.7f; V min at t=%.7f'%(1/s.sol(u)[0]-1,1/s.sol(r)[0]-1,s.sol(v)[0],v,m))
ok(r<u<t_now<v<m<tz,'root order: total, restricted, today, recovery, potential minimum, zero dust')
