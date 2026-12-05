from pathlib import Path
import json
exec(Path(__file__).with_name('independent_euler.py').read_text().split("results={'gamma'")[0])
rows=[]
for n in (16,32,64,128,256,512,1024):
    q=init(n);rho,m,E=q*SCALE;u=m/rho;e=E/rho-.5*u*u
    rf,mf,ef=[face(a,1) for a in (rho,m,e)]
    pf=(GAMMA-1)*rf*ef
    dr,dm,dE=residual(q)*SCALE
    du=(dm-u*dr)/rho
    dp=(GAMMA-1)*(dE-u*dm+.5*u*u*dr)
    row={'n':n,'face_p_max_error':float(max(abs(pf-P0))),
         'face_u_max_error':float(max(abs(mf/rf-U0))),
         'initial_max_dpdt':float(max(abs(dp))),
         'initial_max_dudt':float(max(abs(du)))}
    rows.append(row);print(row)
Path(__file__).with_name('pressure_seed_results.json').write_text(json.dumps(rows,indent=2))
