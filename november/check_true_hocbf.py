"""Validate true lower-order HOCBF values in the original disturbed log."""
from pathlib import Path
import sys,json
import numpy as np
HERE=Path(__file__).resolve().parent
DATA=HERE
sys.path.insert(0,str(DATA))
import safety_critical_direct_h_gp_robustness as r
g=r.g
log=np.load(DATA/'original_gp_trajectory.npz');values=[]
for y in log['y']:
    states=[g.unpack(y,i) for i in range(3)];row=[]
    for i,j in g.E:
        si,sj=states[i],states[j];p=si[0]-sj[0];v=si[1]-sj[1]
        accelerations=[];jerks=[]
        for ind,state in [(i,si),(j,sj)]:
            pp,vv,R,Om,f,q=state;z=R@g.e3;zd=-R@g.hat(g.e3)@Om
            a=(f*z+g.P.m*g.gravity+r.dmod.df(ind,pp,vv))/g.P.m
            adot=(q*z+f*zd+r.dmod.DP[ind]@vv+r.dmod.DV[ind]@a)/g.P.m
            accelerations.append(a);jerks.append(adot)
        a=accelerations[0]-accelerations[1];adot=jerks[0]-jerks[1]
        h=p@p-.8**2;h1=2*p@v;h2=2*v@v+2*p@a;h3=6*v@a+2*p@adot;k=8.
        row.append([h,h1+k*h,h2+2*k*h1+k*k*h,h3+3*k*h2+3*k*k*h1+k**3*h])
    values.append(row)
a=np.asarray(values)
out=dict(true_initial_HOCBF=a[0].tolist(),true_min_HOCBF=a.min(axis=(0,1)).tolist(),
         true_min_eta4=float(log['true_eta4'].min()),
         all_sampled_residual_bounds_hold=bool(np.all(np.abs(log['delta'])<=log['rho']+1e-10)))
(HERE/'true_hocbf_check.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
