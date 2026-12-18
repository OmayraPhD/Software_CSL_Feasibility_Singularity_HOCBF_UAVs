from validate import *
R=json.loads((P/'closed_loop.json').read_text());C=json.loads((P/'config.json').read_text());
def case(name,p,f,m,J,tf,L,gps=None):
 C[name]={'p0':p.tolist(),'pf':f.tolist(),'mass':m.tolist(),'inertia_diag':J.tolist(),'tf':tf};out,z,e=sim(name,p,f,m,J,L,gps=gps,tf=tf);R.append(out);save('closed_loop',R);(P/'config.json').write_text(json.dumps(C,indent=2));return z,e
n=6;c=C['ring6_zero'];p=np.array(c['p0']);f=np.array(c['pf']);m=np.array(c['mass']);J=np.array(c['inertia_diag']);d=np.load(P/'ring6_zero.npz');z=d['z'][::20];e=d['edges'];g=fit(z,m,J,law(n),e);case('ring6_GP',p,f,m,J,8.,law(n),g)
c=C['cross3_zero'];p=np.array(c['p0']);f=np.array(c['pf']);m=np.array([1.1,1.3,1.5]);J=np.tile([.022,.022,.04],(3,1))*(m/1.3)[:,None];p[2,0]=-.35;f[2,0]=.55;z,e=case('hetero_zero',p,f,m,J,7.5,law(3,scale=0));g=fit(z,m,J,law(3),e);case('hetero_GP',p,f,m,J,7.5,law(3),g)
