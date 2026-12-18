# (c) Hugo Hertault 2026, MIT License
"""Book 2, ch.6: the cold-matter weight of a baryon whose mass is dynamical: the Gross-Neveu model at large N.
L = sum_a psi_a (i dslash) psi_a + (g^2/2)(sum_a psi_a psi_a)^2 ; auxiliary sigma ; gap equation 1/g^2 = (N/pi) ln(Lambda/m).
Dashen-Hasslacher-Neveu baryon with n = nu N valence fermions: y = sin(pi nu/2), M_B = (2 N m/pi) y,
sigma(x) = m [1 + y (tanh(y m x - k) - tanh(y m x + k))], k = artanh(y)/2.
(1) Identity: the energy of the baryon state measured with the vacuum mean-field Hamiltonian (sigma frozen at m) exceeds M_B by
    int (sigma - m)^2/(2 g^2) = (N/2 pi) ln(Lambda/m) int (sigma-m)^2 : the Gaussian part of the vacuum modular Hamiltonian
    overweights the baryon by a cutoff-dependent amount, which its collective (1/N) part must remove.
(2) Wedge (Bisognano-Wichmann, exact): Delta K = 2 pi x0 M_B ; hence the collective part carries -2 pi x0 (N/2pi) ln(Lambda/m) int (sigma-m)^2.
(3) Precision: the tangent-wedge weight of Chapter 3 lives in eigenvalues of the reduced state of order exp(-2 pi m R)."""
import numpy as np, sympy as sp
from scipy.integrate import quad
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
# (1) algebra of the identity (per unit length; G = 1/g^2; <psibar psi> = -sigma/g^2 at self-consistency)
s,m,G=sp.symbols('sigma m G',positive=True)
dEMF_minus_M=-(m-s)*s*G-(s**2-m**2)/2*G      # E_MF - M_B per unit length after the fermionic energies cancel
ok(sp.simplify(dEMF_minus_M-G*(s-m)**2/2)==0,'E_MF(baryon; sigma frozen) - M_B = int (sigma-m)^2/(2 g^2)  [symbolic]')
# (2) DHN profile integrals, m = 1, per flavour (divide by N)
def prof(nu):
    y=np.sin(np.pi*nu/2); k=np.arctanh(min(y,1-1e-15))/2
    f=lambda x: y*(np.tanh(y*x-k)-np.tanh(y*x+k))
    J=quad(lambda x: f(x)**2,-60/y,60/y,limit=400,points=[-k/y,k/y])[0]
    return y,J,f
print(' nu    M_B/N m   int(sigma-m)^2 m   excess/M_B at ln(Lambda/m) = 1      at Lambda/m = 1e3')
rows=[]
for nu in (0.1,0.25,0.5,0.75,0.9):
    y,J,f=prof(nu); MB=2*y/np.pi; ex1=J/(2*np.pi)/MB
    rows.append((nu,MB,J,ex1)); print(' %.2f   %.4f     %.4f            %.3f                                  %.2f'%(nu,MB,J,ex1,ex1*np.log(1e3)))
# closed form check: int (tanh(u-k)-tanh(u+k))^2 du = 4(2k coth 2k - 1)   =>   J = y^2 * 4(2k coth2k - 1)/y
for nu in (0.25,0.5,0.75):
    y,J,f=prof(nu); k=np.arctanh(y)/2
    ok(abs(J-4*y*(2*k/np.tanh(2*k)-1))<1e-8,'nu = %.2f: int (sigma-m)^2 = 4 y m (2k coth 2k - 1) = %.5f m'%(nu,J))
# small nu: J -> 4 y (4k^2/3) ~ (4/3) y^3 ; excess/M_B -> y^2/3 = (pi nu/2)^2/3 : the frozen excess vanishes for a weakly bound baryon
y,J,f=prof(0.02); ok(abs(J/(2*np.pi)/(2*y/np.pi)/(y**2/3)-1)<1e-3,'weakly bound baryon (nu -> 0): excess/M_B -> (y^2/3) ln(Lambda/m), the free-particle limit')
# Laue condition: a static baryon has int T^11 = 0, so int Theta = M_B (1+1: Theta = T00 - T11) for any mass mechanism
print('  note: Laue (int T^11 = 0) gives int Theta = M_B for any static state, whatever the mass mechanism')
# (3) precision needed for the tangent-wedge weight
for mR in (2,4,8):
    print('  mR = %d : reduced-state eigenvalues near exp(-2 pi m R) = %.1e'%(mR,np.exp(-2*np.pi*mR)))
ok(np.exp(-2*np.pi*4)<1e-10,'at mR = 4 the relevant eigenvalues are below 1e-10: beyond tensor-network precision, within reach of Gaussian multiprecision')
