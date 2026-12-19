# (c) Hugo Hertault 2026, MIT License
"""Modular Hamiltonian of a ball for a massive free scalar in 3+1 d, angular momentum l (radial lattice).
H_l = 1/2 sum_j [ pi_j^2 + (j+1/2)^2 (phi_{j+1}/(j+1) - phi_j/j)^2 + (l(l+1)/j^2 + m^2) phi_j^2 ],  j = 1..NT.
Ball = sites 1..n. K = pi N pi + phi M phi. A spherical shell at rest at radius r sees
beta = 2 b N b / b.b ; compared with the conformal value 2 pi (R^2-r^2)/(2R) and with the
Rindler bound 2 pi (R - r).
Usage: python3 b2_ch3_radial.py MASS ANGULAR [DIGITS] > lattice_runs/radial/MASS_ANGULAR.txt
Computes the profiles of Chapter 3 (several minutes each at the default 270 digits).
The two quadratures refer to field or momentum displacements. Their average
uses the same phase convention as the nonzero angular momentum files.
""" 
from mpmath import mp, mpf, matrix, sqrt, pi, log, eigsy, exp
import sys
mp.dps = int(sys.argv[3]) if len(sys.argv)>3 else 270
m = mpf(sys.argv[1])
ell = int(sys.argv[2])
n,NT=40,160
Km = matrix(NT, NT)
for j in range(1, NT+1):
    i = j-1
    Km[i, i] += m*m + mpf(ell*(ell+1))/mpf(j)**2 + (mpf(j)+mpf(1)/2)**2/mpf(j)**2
    if j > 1: Km[i, i] += (mpf(j)-mpf(1)/2)**2/mpf(j)**2
    if j < NT:
        Km[i, i+1] = Km[i+1, i] = -(mpf(j)+mpf(1)/2)**2/(mpf(j)*(j+1))
ek, Ok = eigsy(Km)
# Truncate only the rows of the eigenvector matrix, not the exterior lattice.
U=Ok[:n,:]
def fun(f):
    B=U.copy()
    for i in range(NT):
        f0=f(ek[i])
        for j in range(n): B[j,i]*=f0
    return B*U.T
X=fun(lambda e: 1/(2*sqrt(e)))
P=fun(lambda e: sqrt(e)/2)
ex, Ox = eigsy(X)
def dg(v): 
    D = matrix(n, n)
    for i in range(n): D[i, i] = v[i]
    return D
Xh = Ox*dg([sqrt(e) for e in ex])*Ox.T
e2, O = eigsy(Xh*P*Xh)
nu = [sqrt(e) for e in e2]
assert min(nu) > mpf(1)/2, 'increase precision or check the volume'
print('# min nu-1/2 =', mp.nstr(min(nu)-mpf(1)/2, 5))
g = [log((v+mpf(1)/2)/(v-mpf(1)/2))/(2*v) for v in nu]
N = Xh*O*dg(g)*O.T*Xh
R = mpf(n) + mpf(1)/2
Xi=Ox*dg([1/sqrt(e) for e in ex])*Ox.T
M=Xi*O*dg([a*b for a,b in zip(g,e2)])*O.T*Xi
print('# s  r/R   beta_pi   beta_phi   beta_avg   conformal   Rindler (all beta divided by 2 pi R)')
for s in ([mpf('2'),mpf('3'),mpf('4.5')] if m==mpf('0.3') and ell==0 else [mpf('3')]):
    for r0 in range(int(3*s)+1, n-int(3*s)+1, max(1, n//14)):
        b = matrix([exp(-(mpf(j)-r0)**2/(2*s*s)) for j in range(1, n+1)])
        p=(b.T*N*b)[0]/(b.T*b)[0]/(pi*R)
        x=(b.T*M*b)[0]/(b.T*Km[:n,:n]*b)[0]/(pi*R)
        z=mpf(r0)/R
        print(' '.join(mp.nstr(v,15) for v in (s,z,p,x,(x+p)/2,(1-z*z)/2,1-z)))
