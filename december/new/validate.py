import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from model import *
import itertools,json,csv
from scipy.optimize import minimize,linprog
from pathlib import Path
P=Path(__file__).parent

def sim(name,p0,pf,m,J,L,gps=None,nominal=False,tf=7.,dt=.005,kappa=4.,guard=0.):
 n=len(m);e=np.array(list(itertools.combinations(range(n),2)));Z=law(n,scale=0);z=np.zeros((n,20));z[:,:3]=p0;z[:,6:15]=np.eye(3).ravel();z[:,18]=9.81*m;sc=np.tile(S,n);log=[];zs=[];ws=[];init=float(barriers(z,m,J,L,e)[:,:4].min());failure=''
 for step in range(round(10/dt)+1):
  t=step*dt;A=rows(z,m,J,e)*sc;ell=barriers(z,m,J,Z,e)[:,4];true=barriers(z,m,J,L,e);delta=true[:,4]-ell;rho=np.zeros(len(e));ratio=0.
  if gps is not None:
   mu,sig=predict(gps,z,e);mu,sig=mu[0],sig[0];rho=np.abs(mu)+kappa*sig;ratio=float(np.max(np.abs(delta-mu)/(kappa*sig)))
  residual_violation=int(np.any(np.abs(delta)>rho)) if gps is not None else 0;rho=rho+guard
  f=z[:,18];q=z[:,19];lo=np.full((n,4),-1.);hi=-lo;lo[:,0]=np.maximum(-1,(-8*q-16*(f-1))/100);hi[:,0]=np.minimum(1,(-8*q+16*(25-f))/100);lo=lo.ravel();hi=hi.ravel()
  if np.any(lo>hi):failure='actuator infeasible';break
  x=np.clip(track(z,t,p0,pf,m,J,tf).ravel()/sc,lo,hi);b=rho-ell;sl=0.;gamma=np.nan;bounds=list(zip(lo,hi));norm=np.maximum(np.linalg.norm(A,axis=1),1.);An=A/norm[:,None]
  def lp():return linprog(np.r_[np.zeros(len(x)),-1.],A_ub=np.c_[-A,np.ones(len(A))],b_ub=-b,bounds=bounds+[(None,None)],method='highs')
  def qp(start,sl):return minimize(lambda y:.5*np.sum((y-x)**2),start,jac=lambda y:y-x,bounds=bounds,constraints=[{'type':'ineq','fun':lambda y:An@y-(b-sl)/norm,'jac':lambda y:An}],method='SLSQP',options={'ftol':1e-11,'maxiter':80})
  if not nominal and np.min(A@x-b)<-1e-7:
   s=qp(x,0.)
   if np.min(A@s.x-b)<-1e-5:
    l=lp()
    if not l.success:failure='LP solver';break
    gamma=l.x[-1];sl=max(0,-gamma);s=qp(l.x[:-1],sl+1e-7)
    if np.min(A@s.x-b+sl)<-1e-4:failure='QP solver';break
   x=s.x
  if not nominal and step%round(.1/dt)==0 and not np.isfinite(gamma):
   l=lp();gamma=l.x[-1] if l.success else np.nan
  w=(x*sc).reshape(n,4);pd,_,_=ref(t,p0,pf,tf);log.append([t,np.sqrt(np.maximum(true[:,0]+.64,0)).min(),f.min(),f.max(),np.abs(w[:,0]).max(),np.abs(w[:,1:]).max(),gamma,sl,(true[:,4]+A@x).min(),true[:,:4].min(),ratio,residual_violation,np.sqrt(np.mean(np.sum((z[:,:3]-pd)**2,axis=1))),np.min(A@x-b+sl)]);zs.append(z.copy());ws.append(w.copy())
  if step<round(10/dt):z=rk4(z,m,J,L,w,dt)
 log=np.array(log);zs=np.array(zs);np.savez_compressed(P/(name+'.npz'),log=log,z=zs,edges=e,w=np.array(ws));out=dict(name=name,N=n,dt=dt,kappa=kappa,guard=guard,steps=len(log),completed=bool(log[-1,0]>=10-1e-8),failure=failure,dmin=float(log[:,1].min()),fmin=float(log[:,2].min()),fmax=float(log[:,3].max()),nu_max=float(log[:,4].max()),tau_max=float(log[:,5].max()),gamma_sample_min=float(np.nanmin(log[:,6])) if np.isfinite(log[:,6]).any() else None,relaxed_steps=int((log[:,7]>1e-6).sum()),max_slack=float(log[:,7].max()),eta4_min=float(log[:,8].min()),eta0123_min=float(log[:,9].min()),initial_eta_min=init,ratio_max=float(log[:,10].max()),bound_violating_steps=int(log[:,11].sum()),rms_tracking=float(np.sqrt(np.mean(log[:,12]**2))),final_max_error=float(np.linalg.norm(zs[-1,:,:3]-pf,axis=1).max()),min_qp_residual=float(log[:,13].min()));print(json.dumps(out),flush=True);return out,zs[::round(.1/dt)],e

def broad(n,r,count):
 e=np.array(list(itertools.combinations(range(n),2)));z=np.zeros((count*2,n,20));z[:,:,:3]=r.uniform([-3,-3,1],[3,3,3],(count*2,n,3));z[:,:,3:6]=r.uniform(-2,2,(count*2,n,3));z[:,:,6:15]=Rotation.from_rotvec(r.uniform([-.45,-.45,-.5],[.45,.45,.5],(count*2*n,3))).as_matrix().reshape(count*2,n,9);z[:,:,15:18]=r.uniform(-1.5,1.5,(count*2,n,3));z[:,:,18]=r.uniform(7,20,(count*2,n));z[:,:,19]=r.uniform(-10,10,(count*2,n));return z[np.min(np.linalg.norm(z[:,e[:,0],:3]-z[:,e[:,1],:3],axis=-1),axis=1)>=.8][:count]
def stats(name,g,z,m,J,L,e):
 mu,sig=predict(g,z,e);delta=barriers(z,m,J,L,e)[...,4]-barriers(z,m,J,law(len(m),scale=0),e)[...,4];err=np.abs(delta-mu);ratio=err/(4*sig);return dict(name=name,states=len(z),edge_samples=delta.size,rmse=float(np.sqrt(np.mean(err**2))),mean_4sigma=float(np.mean(4*sig)),ratio_p95=float(np.quantile(ratio,.95)),ratio_p99=float(np.quantile(ratio,.99)),ratio_max=float(ratio.max()),envelope_violations=int((ratio>1).sum()),residual_bound_violations=int((np.abs(delta)>np.abs(mu)+4*sig).sum()),coverage=float(np.mean(ratio<=1)))
def save(name,rr):
 (P/(name+'.json')).write_text(json.dumps(rr,indent=2));
 with open(P/(name+'.csv'),'w') as f:w=csv.DictWriter(f,fieldnames=rr[0].keys());w.writeheader();w.writerows(rr)
def run():
 p=np.array([[-2.5,-.15,1.5],[2.5,.15,1.5],[0,-2.5,2.4]]);f=np.array([[2.5,-.15,1.5],[-2.5,.15,1.5],[0,2.5,2.4]]);m=np.full(3,1.3);J=np.tile([.022,.022,.04],(3,1));L=law(3);R=[];O=[];C={}
 def case(name,p,f,m,J,tf,**kw):
  C[name]={'p0':p.tolist(),'pf':f.tolist(),'mass':m.tolist(),'inertia_diag':J.tolist(),'tf':tf};out,z,e=sim(name,p,f,m,J,tf=tf,**kw);R.append(out);save('closed_loop',R);(P/'config.json').write_text(json.dumps(C,indent=2));return z,e
 case('cross3_nominal',p,f,m,J,7,L=law(3,scale=0),nominal=True);z,e=case('cross3_zero',p,f,m,J,7,L=law(3,scale=0));g=fit(z,m,J,L,e);rng=np.random.default_rng(20261210);b=broad(3,rng,3000);loc=perturb(np.repeat(z,10,axis=0),rng,3);loc=loc[np.min(np.linalg.norm(loc[:,e[:,0],:3]-loc[:,e[:,1],:3],axis=-1),axis=1)>=.8]
 for X,nm in [(loc,'local3x'),(b,'broad')]:
  for s in [0,.5,1,1.5,2]:O.append(stats(nm+'_D'+str(s),g,X,m,J,law(3,scale=s),e))
  O.append(stats(nm+'_changed',g,X,m,J,law(3,seed=218),e));O.append(stats(nm+'_nonlinear',g,X,m,J,law(3,nl=.05),e))
 bg=fit(broad(3,np.random.default_rng(20261211),500),m,J,L,e);O.append(stats('broad_retrained_D1',bg,b,m,J,L,e));save('offline',O)
 for o in O:print(json.dumps(o),flush=True)
 rng=np.random.default_rng(42);errs=[]
 for zz in b[:100]:
  w=rng.uniform(-1,1,(3,4))*S;errs.append(np.max(np.abs(barriers(zz,m,J,L,e,w)[:,4]-barriers(zz,m,J,L,e)[:,4]-rows(zz,m,J,e)@w.ravel())))
 (P/'algebra_check.json').write_text(json.dumps({'max_abs_error':float(max(errs)),'states':100,'seed':42}))
 for s in [.5,1.,1.5,2.]:case('cross3_GP_D'+str(s),p,f,m,J,7,L=law(3,scale=s),gps=g)
 for n in [4,6]:
  th=np.arange(n)*2*np.pi/n;pp=np.column_stack((3*np.cos(th),3*np.sin(th),1.5+.25*(np.arange(n)%2)));ff=pp.copy();ff[:,:2]*=-1;mm=np.full(n,1.3);jj=np.tile([.022,.022,.04],(n,1));tf=7.5 if n==4 else 8.;zz,ee=case('ring'+str(n)+'_zero',pp,ff,mm,jj,tf,L=law(n,scale=0));gg=fit(zz,mm,jj,law(n),ee);case('ring'+str(n)+'_GP',pp,ff,mm,jj,tf,L=law(n),gps=gg)
 mm=np.array([1.1,1.3,1.5]);jj=J*(mm/1.3)[:,None];pp=p.copy();ff=f.copy();pp[2,0]=-.35;ff[2,0]=.55;zz,ee=case('hetero_zero',pp,ff,mm,jj,7.5,L=law(3,scale=0));gg=fit(zz,mm,jj,L,ee);case('hetero_GP',pp,ff,mm,jj,7.5,L=L,gps=gg)
if __name__=='__main__':run()
