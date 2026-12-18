import validate as v
import model as mod
from validate import *
R=json.loads((P/'closed_loop.json').read_text());C=json.loads((P/'config.json').read_text())
# Deliberately break perfect symmetry with fixed per-agent time offsets and altitude offsets.
for n in [4,6]:
 th=np.arange(n)*2*np.pi/n;p=np.column_stack((3*np.cos(th),3*np.sin(th),1.5+.18*np.arange(n)));f=p.copy();f[:,:2]*=-1;m=np.full(n,1.3);J=np.tile([.022,.022,.04],(n,1));starts=2.+.55*np.arange(n);duration=4.2
 def stagger(t,p0,pf,tf):
  x=np.clip((t-starts)/duration,0,1)[:,None];d=pf-p0;return p0+(10*x**3-15*x**4+6*x**5)*d,(30*x*x-60*x**3+30*x**4)/duration*d,(60*x-180*x*x+120*x**3)/duration**2*d
 v.ref=stagger;mod.ref=stagger
 for mode in ['zero','GP']:
  name=f'stagger{n}_{mode}';L=law(n,scale=0 if mode=='zero' else 1);o,z,e=sim(name,p,f,m,J,L,gps=None if mode=='zero' else g,tf=7.);R.append(o);C[name]={'p0':p.tolist(),'pf':f.tolist(),'mass':m.tolist(),'inertia_diag':J.tolist(),'starts':starts.tolist(),'duration':duration};save('closed_loop',R);(P/'config.json').write_text(json.dumps(C,indent=2));
  if mode=='zero':g=fit(z,m,J,law(n),e)
