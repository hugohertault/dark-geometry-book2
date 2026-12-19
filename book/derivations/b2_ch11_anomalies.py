# (c) Hugo Hertault 2026, MIT License
# Book 2, ch.11: anomalies of the Standard Model and the couplings of the clock
import sympy as sp, math
ok=lambda c,msg: print(('PASS ' if c else 'FAIL ')+msg)
F=sp.Rational
# one generation, left-handed Weyl fields: (name, SU3 dim, SU2 dim, Y)  [Q = T3 + Y]
gen=[('Q',3,2,F(1,6)),('u^c',3,1,F(-2,3)),('d^c',3,1,F(1,3)),('L',1,2,F(-1,2)),('e^c',1,1,F(1))]
nuR=('nu^c',1,1,F(0))
def anomalies(fields):
    A={}
    A['SU3^3']=sum((1 if n3==3 else 0)*n2*(1 if nm in('Q',) else -1 if nm in('u^c','d^c') else 0) for nm,n3,n2,Y in fields)  # 3 vs 3bar
    A['SU3^2 U1']=sum(n2*Y for nm,n3,n2,Y in fields if n3==3)
    A['SU2^2 U1']=sum(n3*Y for nm,n3,n2,Y in fields if n2==2)
    A['U1^3']=sum(n3*n2*Y**3 for nm,n3,n2,Y in fields)
    A['grav^2 U1']=sum(n3*n2*Y for nm,n3,n2,Y in fields)
    A['SU2 doublets (Witten)']=sum(n3 for nm,n3,n2,Y in fields if n2==2)
    return A
A=anomalies(gen); print('  ',A)
ok(all(v==0 for k,v in A.items() if 'Witten' not in k) and A['SU2 doublets (Witten)']%2==0,'one generation: all perturbative anomalies cancel; 4 doublets (Witten: even)')
ok(sum(n3*n2 for _,n3,n2,_ in gen)==15 and sum(n3*n2 for _,n3,n2,_ in gen+[nuR])==16,'15 Weyl fermions per generation, 16 with nu^c (Dai-Freed Z4 condition: multiple of 16)')
# hypercharge quantisation: general charges, solve anomaly conditions (no nu^c); Yukawa-free
yQ,yu,yd,yL,ye=sp.symbols('yQ yu yd yL ye')
eqs=[2*yQ+yu+yd, 3*yQ+yL, 6*yQ**3+3*yu**3+3*yd**3+2*yL**3+ye**3, 6*yQ+3*yu+3*yd+2*yL+ye]
sols=sp.solve(eqs,[yu,yd,yL,ye],dict=True)
print('   solutions (normalised to yQ):',[{k:sp.simplify(v/yQ) for k,v in s.items()} for s in sols])
ok(any(all(sp.simplify(s[k]/yQ-v)==0 for k,v in {yu:-4,yd:2,yL:-3,ye:6}.items()) for s in sols),'the nonzero-yQ branch includes SM hypercharges up to scale and the relabelling u^c <-> d^c')
# B-L: anomaly-free with nu^c (B = 1/3 for quarks, L = 1 for leptons; conjugates opposite)
BL={'Q':F(1,3),'u^c':F(-1,3),'d^c':F(-1,3),'L':F(-1),'e^c':F(1),'nu^c':F(1)}
fl=gen+[nuR]
cub=sum(n3*n2*BL[nm]**3 for nm,n3,n2,_ in fl); grav=sum(n3*n2*BL[nm] for nm,n3,n2,_ in fl)
mix2=sum(n3*BL[nm] for nm,n3,n2,_ in fl if n2==2)
ok(cub==0 and grav==0 and mix2==0,'B-L anomaly-free with nu^c (cubic, gravitational, SU2^2)')
# B and L separately: SU2^2 anomalies per generation
Bq={'Q':F(1,3)}; mixB=sum(n3*Bq.get(nm,0) for nm,n3,n2,_ in gen if n2==2); mixL=sum(n3*(1 if nm=='L' else 0) for nm,n3,n2,_ in gen if n2==2)
ok(mixB==1 and mixL==1,'SU2^2-B = SU2^2-L = 1 per generation: B+L anomalous (sphalerons, Delta B = Delta L = 3 for 3 generations), B-L not')
# clock coupled to an anomalous current: theta(t) = t/f.
t0=4.35e17; hbar=6.582e-25  # s, GeV s
# QCD: theta-bar < 1e-10 drift over 50 years (nEDM) -> illustrative rate < 1e-10/(50 yr)
yr=3.156e7
inv_f_nedm=1e-10/(50*yr); print('   QCD: nEDM over 50 yr -> illustrative rate < %.1e s^-1 = %.1e GeV'%(inv_f_nedm,inv_f_nedm*hbar))
# vacuum energy: V = chi (1-cos theta), chi^(1/4) = 75.5 MeV; variation over the Hubble time must stay << rho_Lambda
chi=(0.0755)**4; rhoL=2.52e-47
dth=math.sqrt(2*rhoL/chi); print('   QCD vacuum: chi/rho_L = %.1e -> Delta theta over cosmic history < %.1e -> illustrative rate < %.1e s^-1'%(chi/rhoL,dth,dth/t0))
ok(dth/t0<inv_f_nedm,'conditional physical theta estimate below the illustrative 50 yr rate')
# baryogenesis estimate (Carroll-Shu / Shen et al.): n_B/s ~ mu/(g_* T_F), g_* = 106.75, T_F = 131.7 GeV (sphaleron freeze-out)
for TF in (131.7,):
    mu=8.7e-11*106.75*TF
    print('   spontaneous baryogenesis: n_B/s = 8.7e-11 needs mu ~ %.1e GeV (T_F = %.1f GeV)'%(mu,TF))
