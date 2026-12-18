from extend import *
if __name__=='__main__':
 c=C['cross3_zero'];m,J=map(np.array,[c['mass'],c['inertia_diag']]);L=law(3);d=np.load(OLD/'cross3_zero.npz');e=d['edges'];z=d['z'][::20];b=broad(3,np.random.default_rng(20261211),500);test=broad(3,np.random.default_rng(20261214),5000);out=[]
 for mode,X in [('broad',b),('mixed',np.concatenate((b,z)))]:
  g=fit(X,m,J,L,e);k=json.loads((P/('cross3_'+('calibrated' if mode=='broad' else 'mixed')+'_5ms_guard0.json')).read_text())['kappa'];mu,s=predict(g,test,e);zero=barriers(test,m,J,law(3,scale=0),e)[...,4]
  for name,LL in [('D0.5',law(3,scale=.5)),('D1',L),('D1.5',law(3,scale=1.5)),('D2',law(3,scale=2)),('changed',law(3,seed=218)),('nonlinear',law(3,nl=.05))]:
   delta=barriers(test,m,J,LL,e)[...,4]-zero;err=np.abs(delta-mu);out.append(dict(mode=mode,case=name,kappa=k,states=len(test),edge_count=delta.size,rmse=float(np.sqrt(np.mean(err**2))),envelope_violations=int((err>k*s).sum()),bound_violations=int((np.abs(delta)>np.abs(mu)+k*s).sum()),max_ratio=float((err/(k*s)).max()),mean_halfwidth=float(np.mean(k*s))))
 save('fresh_holdout',out)
 for r in out:print(json.dumps(r))
