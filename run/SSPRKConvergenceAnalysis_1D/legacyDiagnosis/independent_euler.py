#!/usr/bin/env python3
"""Independent 1-D ideal-gas Kurganov residual matching solver reconstruction.
Foundation14 sources: vanLeer.H, NVDTVD.H, NVDVTVDV.H,
limitedSurfaceInterpolationScheme.C, LimitedScheme/LimitFuncs.C.
Scalar limitFuncs::magSqr specialization returns phi, not phi squared.
Frozen Jacobian spectra about a nonstationary limited state are diagnostics,
not global nonlinear stability proofs.
"""
import json, math
from pathlib import Path
import numpy as np
R=8314.46261815324/28
CV=1040-R
GAMMA=1040/CV
U0=500.
P0=100000.
RHO0=P0/(R*300.)
SCALE=np.array([RHO0,RHO0*U0,RHO0*U0**2])[:,None]

def face(q,sign):
    nxt=np.roll(q,-1)
    gradf=nxt-q
    gradcf=.5*(nxt-np.roll(q,1))
    if sign<0: gradcf=np.roll(gradcf,-1)
    capped=np.abs(gradcf)>=1000*np.abs(gradf)
    ratio=np.divide(gradcf,gradf,out=np.zeros_like(q),where=gradf!=0)
    r=np.where(capped,2000*np.sign(gradcf)*np.sign(gradf)-1,2*ratio-1)
    limiter=(r+np.abs(r))/(1+np.abs(r))
    return q+.5*limiter*gradf if sign>0 else nxt-.5*limiter*gradf

def init(n):
    x=(np.arange(n)+.5)/n
    rho=RHO0*(1+.1*np.cos(2*np.pi*x))
    e=CV*300/(1+.1*np.cos(2*np.pi*x))
    return np.array([rho,rho*U0,rho*(e+.5*U0**2)])/SCALE

def residual(q):
    rho,m,E=q*SCALE
    u=m/rho
    e=E/rho-.5*u*u
    if np.min(rho)<=0 or np.min(e)<=0: raise ValueError('negative cell rho/e')
    fields=[]
    for sign in (1,-1):
        rf,mf,ef=[face(a,sign) for a in (rho,m,e)]
        uf=mf/rf
        pf=(GAMMA-1)*rf*ef
        if np.min(rf)<=0 or np.min(ef)<=0: raise ValueError('negative face rho/e')
        cf=np.sqrt(GAMMA*(GAMMA-1)*ef)
        fields.append((rf,mf,ef,uf,pf,cf))
    rL,mL,eL,uL,pL,cL=fields[0]
    rR,mR,eR,uR,pR,cR=fields[1]
    ap=np.maximum(np.maximum(uL+cL,uR+cR),0)
    am=np.minimum(np.minimum(uL-cL,uR-cR),0)
    a=ap/(ap-am)
    b=1-a
    aSf=am*a
    vL=a*uL-aSf
    vR=b*uR+aSf
    F=np.array([vL*rL+vR*rR,
                vL*mL+vR*mR+a*pL+b*pR,
                vL*(rL*(eL+.5*uL*uL)+pL)+vR*(rR*(eR+.5*uR*uR)+pR)+aSf*(pL-pR)])
    return -q.shape[1]*(F-np.roll(F,1,axis=1))/SCALE

def diagnostics(q):
    rho,m,E=q*SCALE
    u=m/rho
    e=E/rho-.5*u*u
    p=(GAMMA-1)*rho*e
    return {'rho_min':float(min(rho/RHO0)),'rho_max':float(max(rho/RHO0)),
            'p_min':float(min(p)),'p_max':float(max(p)),
            'u_min':float(min(u)),'u_max':float(max(u))}

results={'gamma':GAMMA,'scalar':[],'spectra':[],'euler':[]}
for C in (.2,.5):
    for n in (16,32,64,128,256,512,1024):
        theta=2*np.pi*np.arange(1,n//2+1)/n
        D=(1-np.exp(-1j*theta))*(1+.5j*np.sin(theta))
        z=-C*D
        fe=np.abs(1+z); rk=np.abs(1+z+.5*z*z)
        modes=np.where(fe>1+1e-12)[0]+1
        results['scalar'].append({'cfl':C,'n':n,'local_ramp_fe_unstable_max_k':int(max(modes)),
                                  'max_fe_gain':float(max(fe)),'max_rk2_gain':float(max(rk))})

n=128
q=init(n)
for eps in (1e-6,1e-7,1e-8):
    J=np.empty((q.size,q.size))
    for j in range(q.size):
        pert=np.zeros_like(q); pert.flat[j]=eps
        J[:,j]=((residual(q+pert)-residual(q-pert))/(2*eps)).ravel()
    eig=np.linalg.eigvals(J)
    for C in (.2,.5):
        dt=C/(U0*n)
        z=dt*eig
        entry={'n':n,'eps':eps,'cfl':C,
               'max_real_eigenvalue':float(max(eig.real)),
               'max_FE_gain':float(max(abs(1+z))),
               'max_RK2_polynomial_gain':float(max(abs(1+z+.5*z*z))),
               'unstable_FE_modes':int(sum(abs(1+z)>1+1e-8)),
               'unstable_RK2_polynomial_modes':int(sum(abs(1+z+.5*z*z)>1+1e-8))}
        results['spectra'].append(entry); print('spectrum',entry,flush=True)

for C in (.2,.5):
    n=128
    steps=round(10*n/C)
    dt=.02/steps
    for scheme in ('FE','SSPRK2'):
        q=init(n); target=q[0].copy()
        entry={'n':n,'cfl':C,'scheme':scheme,'steps_target':steps,'crossings':[]}
        for k in range(steps):
            try:
                one=q+dt*residual(q)
                q=one if scheme=='FE' else .5*q+.5*(one+dt*residual(one))
                diagnostics(q)
            except ValueError as ex:
                entry['failure']=str(ex); entry['failing_time']=(k+1)*dt; break
            if (k+1)%(steps//10)==0:
                item=diagnostics(q)
                item.update(time=(k+1)*dt, rho_rms=float(np.sqrt(np.mean((q[0]-target)**2))))
                entry['crossings'].append(item)
        else:
            entry['completed']=True
            entry['rho_rms']=float(np.sqrt(np.mean((q[0]-target)**2)))
        results['euler'].append(entry)
        print('Euler',entry,flush=True)
        Path(__file__).with_name('independent_euler_results.json').write_text(json.dumps(results,indent=2))

for C in (.2,.5):
    n=128
    x=(np.arange(n)+.5)/n
    q=1+.1*np.cos(2*np.pi*x); target=q.copy()
    steps=round(10*n/C)
    for k in range(steps):
        f=face(q,1)
        q=q-C*(f-np.roll(f,1))
    entry={'n':n,'cfl':C,'scalar_fe_min':float(min(q)),'scalar_fe_max':float(max(q)),
           'scalar_fe_rms':float(np.sqrt(np.mean((q-target)**2)))}
    results['scalar'].append(entry); print('nonlinear scalar',entry,flush=True)
Path(__file__).with_name('independent_euler_results.json').write_text(json.dumps(results,indent=2))
