"""Sampled active-row diagnostics, not a neighbourhood-rank certificate."""
from pathlib import Path
import sys,json
import numpy as np
HERE=Path(__file__).resolve().parent
DATA=HERE
sys.path.insert(0,str(DATA))
import safety_critical_direct_h_geometry_study as g
nom=np.load(DATA/'nominal_training_trajectory.npz');gp=np.load(DATA/'original_gp_trajectory.npz')
ys=[]
for k in range(len(nom['t'])):
 ys.append(np.concatenate([np.r_[nom['p'][k,i],nom['v'][k,i],nom['R'][k,i].ravel(),nom['Omega'][k,i],nom['f'][k,i],nom['q'][k,i]] for i in range(3)]))
ys=np.asarray(ys)
wn=np.empty((len(ys),12))
for i in range(3):wn[:,4*i]=nom['nu'][:,i];wn[:,4*i+1:4*i+4]=nom['tau'][:,i]
results=[]
for case,Y,W,rhos in [('zero_uncertainty',ys,wn,np.zeros((len(ys),3))),('GP_disturbed',gp['y'],gp['w'],gp['rho'])]:
 diagnostics={tol:dict(max_active_rows=0,rank_deficient_samples=0,min_positive_singular_value=None) for tol in [1e-8,1e-6,1e-4]}
 for y,w,rho in zip(Y,W,rhos):
  _,A,r,lb,ub,_=g.build_fourth(y);AS=A@g.Sglob;r=r+rho;u=np.linalg.solve(g.Sglob,w)
  norms=np.linalg.norm(AS,axis=1)
  C=np.r_[-AS/norms[:,None],-np.eye(12),np.eye(12)]
  d=np.r_[-r/norms,-lb,ub];slack=d-C@u
  for tol,diag in diagnostics.items():
   active=C[slack<=tol];m=len(active);diag['max_active_rows']=max(diag['max_active_rows'],m)
   if m:
    sv=np.linalg.svd(active,compute_uv=False)
    deficient=m>12 or sv[-1]<1e-9
    if deficient:diag['rank_deficient_samples']+=1
    else:diag['min_positive_singular_value']=float(min(sv[-1],diag['min_positive_singular_value'] or np.inf))
 results.append({'case':case,'sample_count':len(Y),'thresholds':diagnostics})
out={'normalization':'Collision rows normalized to unit norm; consolidated box representation -u<=-lb, u<=ub. Active if normalized residual <= tolerance.',
     'results':results,'limitations':'Floating-point diagnostic on recorded, inexact QP solutions. Not an exact active-set identification or verification on a neighbourhood or between samples.'}
(HERE/'active_row_results.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
