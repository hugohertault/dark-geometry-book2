"""Book 2, ch.6: the NSVZ low-energy theorem read as a statement on the information metric of Chapter 4.
(1) Spectral forms: chi = int d^4x <Theta Theta>_c = 2 sum |Theta_n0|^2/E_n ;  F = 2 int d^4x |tau| <Theta Theta>_c = 4 sum |Theta_n0|^2/E_n^2.
(2) Free real scalar, Theta = m^2 phi^2: F/V = m^3/16pi from the position-space integral (independent of Chapter 4's mode sum);
    chi grows like (m^4/4pi^2) ln(Lambda/m).
(3) NSVZ: chi_np = -4<Theta> = 16|eps_vac|, eps_vac = -(b/32)<(alpha_s/pi) G^2>.
(4) Spectral bound F_np <= 2 chi_np/Delta (positive spectral weight, gap Delta in the 0++ channel); one-state saturation."""
import numpy as np
from scipy.integrate import quad
from scipy.special import k1
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
m=1.0
# Euclidean propagator of a free scalar in 4D
G=lambda r: m*k1(m*r)/(4*np.pi**2*r)
# <phi^2(x) phi^2(0)>_c = 2 G^2 ; Theta = m^2 phi^2 ; angular integral of |cos| over S^3 = 8 pi/3 ; full S^3 = 2 pi^2
F_pos=2*m**4*2*(8*np.pi/3)*quad(lambda r: r**4*G(r)**2,0,np.inf,limit=400)[0]
ok(abs(F_pos/(m**3/(16*np.pi))-1)<1e-6,'free scalar: F = 2 int |tau| <Theta Theta> = m^3/16pi (position space) : %.8f vs %.8f'%(F_pos,1/(16*np.pi)))
# momentum space spectral sum, F = 4 sum |V|^2/E^2 with E = 2 omega, |V|^2 = m^4/(omega^2) (pair, 1/2 for identical)
F_mom=4*0.5*quad(lambda k: k*k/(2*np.pi**2)*m**4/k**0/(1)*1/(k*k+m*m)/(4*(k*k+m*m)),0,np.inf)[0]
ok(abs(F_mom/(m**3/(16*np.pi))-1)<1e-8,'free scalar: spectral sum 4 sum |Theta_n0|^2/E_n^2 agrees')
# chi with a short-distance cutoff a: 2 m^4 * 2 pi^2 int_a r^3 2 G^2 ... grows like ln(1/a)
chi=lambda a: m**4*2*(2*np.pi**2)*quad(lambda r: r**3*G(r)**2,a,np.inf,limit=400)[0]
sl=(chi(1e-4)-chi(1e-3))/np.log(10)
ok(abs(sl/(m**4/(4*np.pi**2))-1)<1e-2,'free scalar: chi = int <Theta Theta> runs as (m^4/4pi^2) ln(1/a) : slope ratio %.4f'%(sl/(m**4/(4*np.pi**2))))
# UV criterion: for an operator of dimension Delta, F ~ int r^4 r^{-2 Delta} dr converges iff Delta < 5/2 ; G^2 has Delta = 4
# a Delta = 4 operator with <O O> ~ r^-8 at short distance (G^2 at weak coupling): F(a) ~ a^-3
Fa=lambda a: quad(lambda r: r**4*r**-8*np.exp(-r),a,np.inf,limit=400)[0]
ex=np.log(Fa(1e-3)/Fa(2e-3))/np.log(2)
ok(abs(ex-3)<0.01,'Delta = 4 (G^2): the unsubtracted F grows like a^-%.3f, i.e. Lambda_UV^3; Delta = 2 (phi^2) converges'%ex)
# (3)-(4) numbers
print('\nQCD estimate (GeV units)')
rows=[]
for lab,b,G2 in (('QCD, n_f=3, SVZ condensate',9,0.012),('QCD, n_f=3, condensate x2',9,0.024),('pure Yang-Mills, same condensate',11,0.012)):
    eps=b/32*G2; chi_np=16*eps
    for gl,D in (('0++ glueball 1.71 GeV',1.71),('pi pi threshold 0.28 GeV',0.28)):
        Fb=2*chi_np/D; rows.append((lab,gl,eps,chi_np,Fb))
        print('  %-34s %-26s |eps| = %.2e GeV^4  chi_np = %.3f GeV^4  F_np <= %.3f GeV^3  (m_equiv = %.2f GeV)'%(lab,gl,eps,chi_np,Fb,(16*np.pi*Fb)**(1/3)))
eps=9/32*0.012; Fg=32*eps/1.71
ok(abs(eps-3.4e-3)<1e-4,'eps_vac = -(9/32)(0.012 GeV^4) = -3.4e-3 GeV^4 = -(0.24 GeV)^4')
ok(0.05<Fg<0.08,'one-glueball saturation: F_np = 32|eps|/M_G = %.3f GeV^3, the density of a free scalar of mass %.2f GeV'%(Fg,(16*np.pi*Fg)**(1/3)))
Fbos=(6*80.37**3+3*91.19**3+125.2**3)/(16*np.pi)
print('  electroweak bosons (Chapter 4): F/V = %.2e GeV^3 ; ratio to the QCD estimate %.1e'%(Fbos,Fbos/Fg))
