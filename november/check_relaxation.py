"""Additional two-UAV, zero-uncertainty test of the positive-slack branch.

The original three-UAV records are not overwritten. This sampled numerical
check does not certify recursive feasibility or continuous-time regularity.
"""
from pathlib import Path
from dataclasses import replace
import sys,json,warnings
import numpy as np
from scipy.optimize import linprog
warnings.filterwarnings('ignore',category=DeprecationWarning)
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import safety_critical_direct_h_geometry_study as g

g.P=replace(g.P,taumax=.1)
g.N=2;g.M=1;g.E=((0,1),);g.dt=.001;g.T=1.
g.Sblock=np.diag([g.P.numax,g.P.taumax,g.P.taumax,g.P.taumax])
g.Sglob=np.kron(np.eye(2),g.Sblock)
g.P_START=np.array([[-.5,0,1.5],[.5,0,1.5]])
g.P_GOAL=g.P_START.copy()
def initial():
    y=g.init()
    for i in range(2):
        k=i*g.D;y[k+3]=.24 if i==0 else -.24
        theta=-.001 if i==0 else .001
        c=np.cos(theta);s=np.sin(theta)
        y[k+6:k+15]=np.array([[c,0,s],[0,1,0],[-s,0,c]]).ravel()
    return y

def select(t,y):
    states,A,r,lb,ub,terms=g.build_fourth(y)
    if np.any(lb>ub):return None,dict(empty=True)
    a=(A@g.Sglob)[0];r=float(r[0])
    raw=np.concatenate([np.r_[g.nominal_extended(i,t,*state)[1:2],g.nominal_extended(i,t,*state)[2]] for i,state in enumerate(states)])
    # This clipping defines the nominal map used by the numerical controller.
    unom=np.clip(np.linalg.solve(g.Sglob,raw),lb,ub)
    support=float(a@np.where(a>=0,ub,lb));Gamma=support-r;s=max(0.,-Gamma)
    rhs=r-s
    if Gamma<0:
        # Maximal support is necessary for minimum common slack with one row.
        u=np.where(a>0,ub,np.where(a<0,lb,unom))
    elif float(a@unom)>=rhs:
        u=unom
    else:
        low=0.;high=1.
        while a@np.clip(unom+high*a,lb,ub)<rhs:high*=2
        for _ in range(65):
            mid=(low+high)/2
            if a@np.clip(unom+mid*a,lb,ub)<rhs:low=mid
            else:high=mid
        u=np.clip(unom+high*a,lb,ub)
    info=dict(empty=False,Gamma=Gamma,slack=s,eta4=float(a@u-r),
              h=terms[0]['h'],eta=[terms[0][k] for k in ['h','eta1','eta2','eta3']],
              bound_slack=float(np.min(np.r_[u-lb,ub-u])),a=a,r=r,lb=lb,ub=ub,
              u=u,states=states)
    return g.Sglob@u,info

def run(step):
    g.dt=step;y=initial();records=[];states=[];inputs=[];stop=None
    for k,t in enumerate(np.arange(0,g.T+step/2,step)):
        w,info=select(t,y)
        if w is None:stop=dict(time=float(t),reason='Wa_empty');break
        records.append([t,info['Gamma'],info['slack'],info['eta4'],info['h'],info['bound_slack']])
        states.append(y.copy());inputs.append(w)
        if k<round(g.T/step):y=g.rk4(y,w)
    rec=np.asarray(records);ys=np.asarray(states);ws=np.asarray(inputs)
    running=np.maximum.accumulate(rec[:,2]);lower=g.dmin**2-running/g.P.kh**4
    summary=dict(dt=step,stop=stop,duration=float(rec[-1,0]),
                 initial_HOCBF=select(0,initial())[1]['eta'],
                 initial_Gamma=float(rec[0,1]),min_Gamma=float(rec[:,1].min()),
                 max_minimum_slack=float(rec[:,2].max()),
                 positive_slack_samples=int(np.sum(rec[:,2]>1e-8)),
                 min_distance=float(np.sqrt(np.maximum(0,rec[:,4]+g.dmin**2)).min()),
                 min_relaxed_row_residual=float(np.min(rec[:,3]+rec[:,2])),
                 min_squared_distance_minus_predicted_bound=float(np.min(rec[:,4]+running/g.P.kh**4)),
                 min_auxiliary_input_residual=float(rec[:,5].min()),
                 f_range=[float(ys.reshape(-1,2,20)[:,:,18].min()),float(ys.reshape(-1,2,20)[:,:,18].max())],
                 max_abs_nu=float(np.abs(ws[:,[0,4]]).max()),
                 max_abs_tau=float(np.abs(ws[:,[1,2,3,5,6,7]]).max()),
                 max_per_agent_nu_step_change=float(np.abs(np.diff(ws[:,[0,4]],axis=0)).max()),
                 max_normalized_input_jump=float(np.linalg.norm(np.diff(ws,axis=0) @ np.linalg.inv(g.Sglob).T,axis=1).max()))
    np.savez_compressed(HERE/f'relaxation_dt_{step:.4f}.npz',records=rec,y=ys,w=ws,lower_bound=lower)
    return summary

if __name__=='__main__':
    outcomes=[run(.001),run(.0005)]
    result=dict(protocol='New zero-uncertainty two-agent stress test; original three-agent experiment unchanged.',outcomes=outcomes,
                limitations='Sampled integration only; does not certify the intersample inequality, recursive feasibility, or constant-rank hypotheses.')
    (HERE/'relaxation_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)
