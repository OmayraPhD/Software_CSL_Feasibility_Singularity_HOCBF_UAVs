"""A three-vehicle physical snapshot: each collision row feasible, jointly not."""
from pathlib import Path
import sys,json,warnings
from dataclasses import replace
import numpy as np
from scipy.optimize import linprog,minimize,Bounds,LinearConstraint
warnings.filterwarnings('ignore',category=DeprecationWarning)
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import safety_critical_direct_h_geometry_study as g
g.P=replace(g.P,taumax=.2)
g.Sglob=np.kron(np.eye(3),np.diag([100.,.2,.2,.2]))
y=g.init();theta=.001;c=np.cos(theta);s=np.sin(theta)
R=np.array([[c,0,s],[0,1,0],[-s,0,c]])
for i in range(3):
 k=i*g.D;y[k:k+3]=[i-1,0,1.5];y[k+3:k+6]=[.48*(1-i),0,0]
 y[k+6:k+15]=R.ravel()
states,A,r,lb,ub,terms=g.build_fourth(y);AS=A@g.Sglob
individual=g.individual_box_margins(AS,r,lb,ub)
lp=linprog(np.r_[np.zeros(12),-1.],A_ub=np.c_[-AS,np.ones(3)],b_ub=-r,
           bounds=list(zip(lb,ub))+[(None,None)],method='interior-point',options={'tol':1e-10})
assert lp.success
Gamma=float(lp.x[-1]);slack=max(0.,-Gamma)
lam=np.array([.5,0.,.5]);dual_row=AS.T@lam
dual_upper=float(dual_row@np.where(dual_row>=0,ub,lb)-lam@r)
assert abs(dual_upper-Gamma)<1e-6
rhs=r-slack
# Symmetric candidate gives a feasible start; SLSQP selects the unique QP optimizer.
sol=minimize(lambda u:.5*(u@u),lp.x[:-1],jac=lambda u:u,bounds=Bounds(lb,ub),
             constraints=[LinearConstraint(AS,rhs,np.inf)],method='SLSQP',
             options={'ftol':1e-12,'maxiter':500})
assert sol.success and np.min(AS@sol.x-rhs)>-1e-7
assert Gamma<0 and np.min(individual)>0
data=dict(protocol='New zero-uncertainty, fixed physical three-UAV snapshot; not a new flight.',
          positions=[s[0].tolist() for s in states],velocities=[s[1].tolist() for s in states],
          common_pitch=theta,torque_bound=.2,nu_bound=100.,initial_thrust=g.P.m*g.P.g0,
          initial_HOCBF=[[z[k] for k in ['h','eta1','eta2','eta3']] for z in terms],
          row_norms=np.linalg.norm(AS,axis=1).tolist(),individual_margins=individual.tolist(),
          aggregate_margin=Gamma,minimum_common_slack=slack,
          dual_weights=lam.tolist(),dual_upper_bound=dual_upper,duality_gap=dual_upper-Gamma,
          relaxed_row_residual=(AS@sol.x-rhs).tolist(),normalized_optimizer=sol.x.tolist(),
          min_input_bound_residual=float(np.min(np.r_[sol.x-lb,ub-sol.x])))
(HERE/'joint_conflict_results.json').write_text(json.dumps(data,indent=2)+'\n')
print(json.dumps(data,indent=2),flush=True)
