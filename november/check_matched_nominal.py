"""Reproduce the additional matched nominal and original nominal positions."""
from pathlib import Path
import sys,json
import numpy as np
HERE=Path(__file__).resolve().parent
DATA=HERE
sys.path.insert(0,str(DATA))
import safety_critical_direct_h_geometry_study as g

def extended_nominal():
    y=g.init();ts=np.arange(0,g.T+g.dt/2,g.dt);ys=[];ws=[];ds=[]
    for k,t in enumerate(ts):
        states,A,r,lb,ub,terms=g.build_fourth(y)
        if np.any(lb>ub):raise RuntimeError(('Empty Wa',float(t)))
        raw=[]
        for i,state in enumerate(states):
            _,nu,tau=g.nominal_extended(i,t,*state);raw.extend(np.r_[nu,tau])
        u=np.clip(np.linalg.solve(g.Sglob,np.asarray(raw)),lb,ub);w=g.Sglob@u
        ys.append(y.copy());ws.append(w)
        ds.append([np.linalg.norm(states[i][0]-states[j][0]) for i,j in g.E])
        if k<len(ts)-1:y=g.rk4(y,w)
    np.savez_compressed(HERE/'extended_nominal_trajectory.npz',t=ts,y=ys,w=ws,dist=ds)
    result={'protocol':'Matched extended-input nominal with actuator/auxiliary thrust constraints only. Original 3-UAV geometry and gains; no collision inequalities.',
            'min_distance':float(np.min(ds)),'dt':g.dt}
    (HERE/'extended_nominal_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)

def direct_nominal_positions():
    y=g.init0();ts=np.arange(0,g.T+g.dt/2,g.dt);pos=[]
    for k,t in enumerate(ts):
        states=[g.unpack0(y,i) for i in range(g.N)]
        pos.append(np.asarray([s[0] for s in states]))
        ft=[g.nominal_force_torque(i,t,*state) for i,state in enumerate(states)]
        if k<len(ts)-1:y=g.rk4_0(y,np.asarray([x[0] for x in ft]),np.asarray([x[1] for x in ft]))
    pos=np.asarray(pos)
    dd=np.asarray([np.linalg.norm(pos[:,i]-pos[:,j],axis=1) for i,j in g.E]).T
    frozen=np.load(DATA/'comparison_runs.npz')
    assert np.max(np.abs(dd.min(axis=1)-frozen['nom_d']))<1e-10
    np.savez_compressed(HERE/'nominal_video_trajectory.npz',t=ts,p=pos,dist=dd)

if __name__=='__main__':extended_nominal();direct_nominal_positions()
