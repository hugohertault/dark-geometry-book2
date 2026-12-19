# (c) Hugo Hertault 2026, MIT License
# Book 2, ch.1: information geometry checks (Fisher-Rao, Cencov, quantum metrics, modular family)
import math, numpy as np, sympy as sp
from scipy.linalg import expm, logm
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)

# 1. Bernoulli: Fisher metric = Hessian of KL = 1/(p(1-p))
p,q,t=sp.symbols('p q t',positive=True)
KL=p*sp.log(p/q)+(1-p)*sp.log((1-p)/(1-q))
g=sp.simplify(sp.diff(KL,q,2).subs(q,p))
ok(sp.simplify(g-1/(p*(1-p)))==0,'Bernoulli Fisher = d2 KL = 1/(p(1-p))')
# Fisher of Bernoulli via score variance
score=sp.diff(sp.log(p),p); score0=sp.diff(sp.log(1-p),p)
ok(sp.simplify(p*score**2+(1-p)*score0**2-g)==0,'score variance = Hessian of KL')
# 2. Hellinger embedding: p = cos^2 th -> ds^2 = 4 dth^2 ; distance = 2 arccos(sqrt(p1p2)+sqrt((1-p1)(1-p2)))
th=sp.symbols('theta',positive=True)
ok(sp.simplify(g.subs(p,sp.cos(th)**2)*sp.diff(sp.cos(th)**2,th)**2-4)==0,'p=cos^2(theta): ds^2 = 4 dtheta^2 (round circle)')
thH=math.acos(math.sqrt(2/3))
print('   theta_H = arccos sqrt(2/3) = %.6f rad = %.4f deg ; cos^2 = %.6f'%(thH,math.degrees(thH),math.cos(thH)**2))
dFR=lambda a,b: 2*math.acos(math.sqrt(a*b)+math.sqrt((1-a)*(1-b)))
ok(abs(dFR(1.0,2/3)-2*thH)<1e-12,'Fisher-Rao distance(p=1, p=2/3) = 2 theta_H')
# 3. A metric posed on the values of I, dI^2/(I^2(1-I)^2), is NOT the Bernoulli Fisher metric in any chart
I,u=sp.symbols('I u',real=True)
old=1/(I**2*(1-I)**2)
print('   ratio old/Fisher =',sp.simplify(old/(1/(I*(1-I)))),' (not constant)')
# In the natural (logit) chart the true Fisher metric is Var = I(1-I), not 1
Iu=1/(1+sp.exp(-u))
gu=sp.simplify((1/(I*(1-I))).subs(I,Iu)*sp.diff(Iu,u)**2)
ok(all(abs(float((gu-Iu*(1-Iu)).subs(u,uv)))<1e-12 for uv in (-3,-0.4,0.7,2.5)),'Fisher metric in logit chart = I(1-I) du^2 (= variance), not du^2')
ok(sp.simplify(sp.diff(sp.log(1+sp.exp(u)),u,2)-Iu*(1-Iu))==0,'= Hessian of log-partition log(1+e^u)')
# 4. Exponential (Gibbs) family: Fisher in beta = Var(K) = -d<K>/dbeta ; dS/dbeta = -beta Var K
rng=np.random.default_rng(1); Ev=np.sort(rng.exponential(1.0,40))
def stats(b):
    w=np.exp(-b*Ev); Z=w.sum(); P=w/Z; m=(P*Ev).sum(); v=(P*Ev**2).sum()-m**2
    S=-(P*np.log(P)).sum(); return m,v,S,P
b0=1.0; h=1e-5
m,v,S,P=stats(b0)
dm=(stats(b0+h)[0]-stats(b0-h)[0])/(2*h); dS=(stats(b0+h)[2]-stats(b0-h)[2])/(2*h)
Pp,Pm=stats(b0+h)[3],stats(b0-h)[3]; dlP=(np.log(Pp)-np.log(Pm))/(2*h); Fis=(P*dlP**2).sum()
ok(abs(Fis-v)<1e-6,'Gibbs family: Fisher(beta) = Var(K)  (%.6f vs %.6f)'%(Fis,v))
ok(abs(dm+v)<1e-6,'d<K>/dbeta = -Var(K)')
ok(abs(dS+b0*v)<1e-6,'dS/dbeta = -beta Var(K)')
# 5. Quantum: SLD <= BKM <= RLD on a qubit; BKM = Hessian of Umegaki relative entropy
def rho_of(x):
    r=np.array([0.3+0.2*x,0.1,0.25-0.1*x]); 
    sx=np.array([[0,1],[1,0]]);sy=np.array([[0,-1j],[1j,0]]);sz=np.diag([1,-1])
    return 0.5*(np.eye(2)+r[0]*sx+r[1]*sy+r[2]*sz)
def Srel(a,b): return np.real(np.trace(a@(logm(a)-logm(b))))
x0=0.2; eps=1e-4
r0=rho_of(x0); dr=(rho_of(x0+eps)-rho_of(x0-eps))/(2*eps)
lam,U=np.linalg.eigh(r0); D=U.conj().T@dr@U
def metric(f):  # Petz monotone metric with Morozova-Chentsov function c(a,b)
    s=0
    for i in range(2):
        for j in range(2):
            s+=abs(D[i,j])**2*f(lam[i],lam[j])
    return s
c_SLD=lambda a,b: 2/(a+b)
c_BKM=lambda a,b: (math.log(a)-math.log(b))/(a-b) if abs(a-b)>1e-14 else 1/a
c_RLD=lambda a,b: (a+b)/(2*a*b)
gS,gB,gR=metric(c_SLD),metric(c_BKM),metric(c_RLD)
hess=(Srel(rho_of(x0+eps),r0)+Srel(rho_of(x0-eps),r0))/eps**2
print('   qubit metrics: SLD=%.6f  BKM=%.6f  RLD=%.6f ; Hessian of S_rel=%.6f'%(gS,gB,gR,hess))
ok(gS<=gB<=gR,'SLD (minimal) <= BKM <= RLD (maximal)')
ok(abs(hess-gB)/gB<1e-3,'BKM metric = Hessian of Umegaki relative entropy')
# 6. Cramer-Rao on the entanglement coefficient of the Hubble diamond (holographic capacity C = S_ent)
G=6.67430e-11; c=2.99792458e8; hbar=1.054571817e-34; Mpc=3.0856775814e22
lP2=hbar*G/c**3; H0=67.4e3/Mpc; RH=c/H0
S_BH=math.pi*RH**2/lP2
OL=0.685; Or=9.1e-5; wtot=(Or/3-OL)/1.0
Isat=(1-3*wtot)/10
print('   S_BH(Hubble) = %.3e ; I_today = (1-3w_tot)/10 = %.4f'%(S_BH,Isat))
dI=math.sqrt(Isat/S_BH)
print('   modular-family Cramer-Rao lower bound at C=S: sqrt(I/S_BH) = %.2e'%dI)
ok(dI<1e-60,'conditional lower bound below 1e-60 for this modular model only')
# lab-scale diamond (1 m): S ~ pi R^2/lP^2
S1=math.pi*1.0**2/lP2; print('   1 m diamond: S = %.2e, floor on I ~ S^-1/2 = %.1e'%(S1,S1**-0.5))
# Interferometer scale modular fluctuation (Verlinde-Zurek): dK/K = 1/sqrt(K)
