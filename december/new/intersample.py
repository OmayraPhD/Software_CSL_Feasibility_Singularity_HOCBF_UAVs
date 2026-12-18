from validate import *
from concurrent.futures import ProcessPoolExecutor
OLD=P.parent/'LCSS_validation_v2';C=json.loads((OLD/'config.json').read_text())
def rhs_batch(z,m,J,L,w):
 p,v,R,o,f,q=unpack(z);a,_,_,od=jets(z,m,J,L,w);rd=np.cross(o[...,None,:],np.eye(3)).swapaxes(-2,-1);return np.concatenate((v,a,(R@rd).reshape(z.shape[:-1]+(9,)),od,q[...,None],w[...,0,None]),-1)
def partial(z,m,J,L,w,dt):
 k1=rhs_batch(z,m,J,L,w);k2=rhs_batch(z+dt*k1/2,m,J,L,w);k3=rhs_batch(z+dt*k2/2,m,J,L,w);k4=rhs_batch(z+dt*k3,m,J,L,w);out=z+dt*(k1+2*k2+2*k3+k4)/6;u,_,vh=np.linalg.svd(out[...,6:15].reshape(out.shape[:-1]+(3,3)));out[...,6:15]=(u@vh).reshape(out.shape[:-1]+(9,));return out
def audit(p):
 r=json.loads(p.read_text());c=C[r['scenario']+'_zero'];m,J=map(np.array,[c['mass'],c['inertia_diag']]);n=len(m);L=law(n,scale=0 if r['mode']=='zero' else 1);dt=r['dt'];d=np.load(p.with_suffix('.npz'));z=d['z'];w=d['w'];e=d['edges'];i,j=e.T;zs=z[:-1];ws=w[:-1];out=partial(zs,m,J,L,ws,dt);err=float(np.max(np.abs(out-z[1:])));assert err<1e-8,err
 mind=r['dmin'];mineta=r['eta0123_min'];mine4=r['eta4_min'];mind_inner=np.inf
 for a in [.25,.5,.75]:
  x=partial(zs,m,J,L,ws,a*dt);b=barriers(x,m,J,L,e,ws);di=float(np.linalg.norm(x[:,i,:3]-x[:,j,:3],axis=-1).min());mind=min(mind,di);mind_inner=min(mind_inner,di);mineta=min(mineta,float(b[...,:4].min()));mine4=min(mine4,float(b[...,4].min()))
 # Exact thrust polynomial on each held-input interval.
 f=zs[...,18];q=zs[...,19];nu=ws[...,0];tcrit=np.clip(np.divide(-q,nu,out=np.zeros_like(q),where=np.abs(nu)>1e-15),0,dt);fc=f+q*tcrit+.5*nu*tcrit*tcrit;fe=f+q*dt+.5*nu*dt*dt;fmin=float(min(f.min(),fc.min(),fe.min()));fmax=float(max(f.max(),fc.max(),fe.max()))
 # Chord lower bound for zero-force uncertainty only, conditional on exact endpoints.
 chord=None
 if r['mode']=='zero':
  pp=z[:,i,:3]-z[:,j,:3];a=pp[:-1];v=pp[1:]-a;t=np.clip(np.divide(-dot(a,v),dot(v,v),out=np.zeros_like(dot(a,v)),where=dot(v,v)>0),0,1);D=np.linalg.norm(a+t[...,None]*v,axis=-1);M=fmax*(1/m[i]+1/m[j]);chord=float((D-M*dt**2/8).min())
 return dict(name=r['name'],dt=dt,interior_samples=3*(len(z)-1),endpoint_reconstruction_max_error=err,dmin_with_interior=mind,interior_dmin=mind_inner,eta0123_min_with_interior=mineta,eta4_min_with_interior=mine4,thrust_polynomial_min=fmin,thrust_polynomial_max=fmax,conditional_chord_lower_bound=chord)
if __name__=='__main__':
 pp=sorted(P.glob('*guard*.json')); 
 with ProcessPoolExecutor(max_workers=4) as ex: rr=list(ex.map(audit,pp))
 save('intersample',rr)
 for r in rr:print(json.dumps(r))
