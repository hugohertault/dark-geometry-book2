# (c) Hugo Hertault 2026, MIT License
"""Book 2, ch.15: the dark clock as the time of quantum cosmology (flat FRW minisuperspace, mimetic dust with potential).
H_tot = N [ -(2 pi G/3) p_a^2/a + p_phi + a^3 V(phi) ]  (Brown-Kuchar form of a dust clock with a potential).
Checks: (1) Hamilton's equations give phi = t, Friedmann with eps = p_phi/a^3, and the exchange law eps' + 3 H eps = -V'.
(2) Write C=p_phi-h with p_phi=-i d_phi. For t=phi the generator is -h.
    The dust observable h obeys d<h>/dt = -<a^3> dV/dt for prescribed V.
    Finite-volume grid with zero boundary values and p(1/a)p ordering.
"""
import numpy as np, sympy as sp
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
t,G=sp.symbols('t G',positive=True); a=sp.Function('a')(t); pa=sp.Function('p_a')(t); phi=sp.Function('phi')(t); pphi=sp.Function('p_phi')(t)
A,PA,PH,PP=sp.symbols('A P_A PHI P_PHI'); Vf=sp.Function('V')
H=-(2*sp.pi*G/3)*PA**2/A+PP+A**3*Vf(PH)
sub={A:a,PA:pa,PH:phi,PP:pphi}
eqs=dict(adot=sp.diff(H,PA).subs(sub),padot=-sp.diff(H,A).subs(sub),phidot=sp.diff(H,PP).subs(sub),pphidot=-sp.diff(H,PH).subs(sub))
ok(eqs['phidot']==1,'phi-dot = 1: the clock field is the proper time (N = 1)')
# constraint H = 0 -> Friedmann: with p_a from a-dot
pa_of=sp.solve(sp.Eq(sp.diff(a,t),eqs['adot']),pa)[0]
constraint=H.subs(sub).subs(pa,pa_of)
Hub2=sp.solve(sp.Eq(constraint,0),sp.diff(a,t)**2)[0]/a**2
eps=pphi/a**3
ok(sp.simplify(Hub2-8*sp.pi*G/3*(eps+Vf(phi)))==0,'constraint = Friedmann equation H^2 = (8 pi G/3)(eps + V), eps = p_phi/a^3')
ok(sp.simplify(eqs['pphidot']+a**3*sp.diff(Vf(phi),phi))==0,'p_phi-dot = -a^3 V\'(phi): d(eps a^3)/dt = -a^3 dV/dt, the exchange law')
# (2) quantum check on a grid: h(t) = K p^2 - x^3 V(t) on x = a in (0.2, 3); Crank-Nicolson evolution; compare d<h>/dt with <dh/dt>
import scipy.sparse as sps, scipy.sparse.linalg as spl
n=400; x=np.linspace(0.2,3.0,n); dx=x[1]-x[0]; K=0.05
# Symmetric flux discretisation, exterior wave function zero.
face=1/(np.r_[x-dx/2,x[-1]+dx/2])
kin=(K/dx**2*sps.diags([-face[1:-1],face[:-1]+face[1:],-face[1:-1]],[-1,0,1])).tocsc()
V=lambda s: 0.7+0.3*np.cos(2*s); dV=lambda s: -0.6*np.sin(2*s)
hm=lambda s: (kin-sps.diags(x**3*V(s))).tocsc()
psi=np.exp(-(x-1.2)**2/(2*0.08**2))*np.exp(1j*2*x); psi/=np.linalg.norm(psi)
dt=2e-4; Es=[]; Ds=[]; ts=[]; I1=sps.identity(n,format='csc')
s=0.0
for k in range(1500):
    if k%50==0:
        Es.append(np.real(psi.conj()@(hm(s)@psi))); Ds.append(np.real(psi.conj()@(-x**3*dV(s)*psi))); ts.append(s)
    Hm=-hm(s+dt/2); psi=spl.spsolve(I1+0.5j*dt*Hm,(I1-0.5j*dt*Hm)@psi); s+=dt
Es=np.array(Es); Ds=np.array(Ds); ts=np.array(ts)
lhs=np.gradient(Es,ts); err=np.max(np.abs(lhs[1:-1]-Ds[1:-1]))/np.max(np.abs(Ds))
ok(err<1e-3,'quantum: d<h>/dt = <dh/dt> = -<a^3> dV/dt along a wave packet (relative error %.1e)'%err)
ok(abs(np.linalg.norm(psi)-1)<1e-10, 'Crank-Nicolson norm conservation')
pp=sp.symbols('p', real=True)
dust=2*sp.pi*G*PA**2/(3*A)-A**3*Vf(PH)
ok(sp.simplify(H-(PP-dust))==0, 'C = p_phi - h and hence H_red = -h for t=phi')
# Check the sign dynamically: initial positive phase gradient gives
# a negative velocity under -h. The energy identity alone is sign blind.
state0=np.exp(-(x-1.2)**2/(2*0.08**2))*np.exp(1j*2*x); state0/=np.linalg.norm(state0)
dpsi=1j*(hm(0)@state0)
velocity=2*np.real(np.vdot(state0,x*dpsi))
print('   initial velocity %.8f'%velocity)
ok(velocity<0,'negative grid velocity for a packet with positive p_a')
