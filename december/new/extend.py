import validate as v
import model as mod
from validate import *
import sys
from concurrent.futures import ProcessPoolExecutor
OLD=P.parent/'LCSS_validation_v2'
C=json.loads((OLD/'config.json').read_text())
def run_case(task):
 scenario,mode,dt,guard=task
 c=C[scenario+'_zero'];p,f,m,J=map(np.array,[c['p0'],c['pf'],c['mass'],c['inertia_diag']]);n=len(m);tf=c.get('tf',7.);L=law(n);g=None;kappa=4.;v.ref=mod.ref=original_ref
 if 'starts' in c:
  starts=np.array(c['starts']);duration=c['duration']
  def stagger(t,p0,pf,tf):
   x=np.clip((t-starts)/duration,0,1)[:,None];d=pf-p0;return p0+(10*x**3-15*x**4+6*x**5)*d,(30*x*x-60*x**3+30*x**4)/duration*d,(60*x-180*x*x+120*x**3)/duration**2*d
  v.ref=mod.ref=stagger
 if mode=='zero':L=law(n,scale=0)
 else:
  d=np.load(OLD/(scenario+'_zero.npz'));e=d['edges'];z=d['z'][::20]
  if mode=='trajectory':g=fit(z,m,J,L,e)
  elif mode in ['broad4','calibrated','mixed']:
   X=broad(n,np.random.default_rng(20261211),500)
   if mode=='mixed':X=np.concatenate((X,z))
   g=fit(X,m,J,L,e)
   if mode!='broad4':
    cal=broad(n,np.random.default_rng(20261212),3000);mu,s=predict(g,cal,e);delta=barriers(cal,m,J,L,e)[...,4]-barriers(cal,m,J,law(n,scale=0),e)[...,4];kappa=float(np.max(np.abs(delta-mu)/s));del cal,mu,s,delta
   test=broad(n,np.random.default_rng(20261213),3000);mu,s=predict(g,test,e);delta=barriers(test,m,J,L,e)[...,4]-barriers(test,m,J,law(n,scale=0),e)[...,4];q=dict(test_count=delta.size,test_envelope_violations=int((np.abs(delta-mu)>kappa*s).sum()),test_bound_violations=int((np.abs(delta)>np.abs(mu)+kappa*s).sum()),mean_halfwidth=float(np.mean(kappa*s)),test_rmse=float(np.sqrt(np.mean((delta-mu)**2))));del test,mu,s,delta
 name=f'{scenario}_{mode}_{dt*1000:g}ms_guard{guard:g}'
 out,_,_=sim(name,p,f,m,J,L,gps=g,tf=tf,dt=dt,kappa=kappa,guard=guard);out.update(scenario=scenario,mode=mode)
 if mode in ['broad4','calibrated','mixed']:out.update(q)
 (P/(name+'.json')).write_text(json.dumps(out,indent=2));return out
original_ref=mod.ref
if __name__=='__main__':
 tasks=[(s,'zero',d,0.) for s in ['ring4','ring6'] for d in [.0025,.00125]]+[(s,'zero',.005,5.) for s in ['ring4','ring6']]+[('cross3',mode,.005,0.) for mode in ['broad4','calibrated','mixed']]+[('ring6','trajectory',.0025,0.),('stagger6','trajectory',.0025,0.)]
 if len(sys.argv)>1:tasks=[tasks[int(i)] for i in sys.argv[1:]]
 with ProcessPoolExecutor(max_workers=4) as ex:
  for o in ex.map(run_case,tasks):print('DONE',o['name'],flush=True)
