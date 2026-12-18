import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve,solve_triangular
G=np.array([0,0,-9.81]); E=np.array([0,0,1.]); H=np.array([[0,-1.,0],[1,0,0],[0,0,0]]); S=np.array([100,2.5,2.5,2.5])
def dot(a,b):return np.sum(a*b,axis=-1)
def mv(A,x):return np.einsum('...ij,...j->...i',A,x)
def unpack(z):return z[...,:3],z[...,3:6],z[...,6:15].reshape(z.shape[:-1]+(3,3)),z[...,15:18],z[...,18],z[...,19]
def law(n,seed=217,scale=1.,nl=0.):
 r=np.random.default_rng(seed);return (-r.uniform(.025,.075,(n,3))*scale,-r.uniform(.08,.20,(n,3))*scale,r.uniform(-.12,.12,(n,3))*scale,-r.uniform(.003,.008,(n,3))*scale,r.uniform(-.008,.008,(n,3))*scale,nl)
def jets(z,m,J,L,w=None):
 p,v,R,o,f,q=unpack(z);dp,dv,bf,kt,bt,nl=L
 if w is None:w=np.zeros(z.shape[:-1]+(4,))
 od=(w[...,1:]+kt*o+bt-np.cross(o,J*o))/J;ez=R[..., :,2];ezd=mv(R,np.cross(o,E));ezdd=mv(R,np.cross(o,np.cross(o,E))+np.cross(od,E))
 a=f[...,None]*ez/m[...,None]+G+(dp*p+dv*v+bf+nl*np.sin(p))/m[...,None];j=(q[...,None]*ez+f[...,None]*ezd+dp*v+dv*a+nl*np.cos(p)*v)/m[...,None];s=(w[...,0,None]*ez+2*q[...,None]*ezd+f[...,None]*ezdd+dp*a+dv*j+nl*(np.cos(p)*a-np.sin(p)*v*v))/m[...,None];return a,j,s,od

def barriers(z,m,J,L,e,w=None):
 a,j,s,_=jets(z,m,J,L,w);i,k=e.T;p=z[...,i,:3]-z[...,k,:3];v=z[...,i,3:6]-z[...,k,3:6];a=a[...,i,:]-a[...,k,:];j=j[...,i,:]-j[...,k,:];s=s[...,i,:]-s[...,k,:];h=dot(p,p)-.64;h1=2*dot(p,v);h2=2*(dot(v,v)+dot(p,a));h3=6*dot(v,a)+2*dot(p,j);h4=6*dot(a,a)+8*dot(v,j)+2*dot(p,s);return np.stack((h,h1+8*h,h2+16*h1+64*h,h3+24*h2+192*h1+512*h,h4+32*h3+384*h2+2048*h1+4096*h),-1)
def rows(z,m,J,e):
 p,v,R,o,f,q=unpack(z);b=np.concatenate((R[:,:,2,None]/m[:,None,None],-f[:,None,None]*(R@H)/m[:,None,None]/J[:,None,:]),-1);i,k=e.T;d=p[i]-p[k];A=np.zeros((len(i),len(m),4));A[np.arange(len(i)),i]=2*np.einsum('ei,eij->ej',d,b[i]);A[np.arange(len(i)),k]=-2*np.einsum('ei,eij->ej',d,b[k]);return A.reshape(len(i),-1)
def rhs(z,m,J,L,w):
 p,v,R,o,f,q=unpack(z);a,_,_,od=jets(z,m,J,L,w);rd=np.cross(o[:,None,:],np.eye(3)[None,:,:]).transpose(0,2,1);return np.concatenate((v,a,(R@rd).reshape(len(m),9),od,q[:,None],w[:,0,None]),1)
def rk4(z,m,J,L,w,dt):
 k1=rhs(z,m,J,L,w);k2=rhs(z+dt*k1/2,m,J,L,w);k3=rhs(z+dt*k2/2,m,J,L,w);k4=rhs(z+dt*k3,m,J,L,w);z=z+dt*(k1+2*k2+2*k3+k4)/6;u,_,vh=np.linalg.svd(z[:,6:15].reshape(-1,3,3));z[:,6:15]=(u@vh).reshape(-1,9);return z

def ref(t,p0,pf,tf):
 x=np.clip((t-3)/(tf-3),0,1);d=tf-3;return p0+(10*x**3-15*x**4+6*x**5)*(pf-p0),(30*x*x-60*x**3+30*x**4)/d*(pf-p0),(60*x-180*x*x+120*x**3)/d**2*(pf-p0)
def track(z,t,p0,pf,m,J,tf):
 p,v,R,o,f,q=unpack(z);pd,vd,ad=ref(t,p0,pf,tf);F=m[:,None]*(ad-G-4.5*(p-pd)-3.4*(v-vd));b3=F/np.maximum(np.linalg.norm(F,axis=1,keepdims=True),1e-10);b2=np.cross(b3,[1.,0,0]);b2/=np.maximum(np.linalg.norm(b2,axis=1,keepdims=True),1e-10);Rd=np.stack((np.cross(b2,b3),b2,b3),-1);M=Rd.transpose(0,2,1)@R-R.transpose(0,2,1)@Rd;er=.5*np.stack((M[:,2,1],M[:,0,2],M[:,1,0]),-1);return np.column_stack((25*(dot(F,R[:,:,2])-f)-10*q,-7*er-.85*o+np.cross(o,J*o)))
class GP:
 def __init__(self,x,y):
  self.xm=x.mean(0);self.xs=np.maximum(x.std(0),1e-6);self.ym=y.mean();self.ys=max(y.std(),1e-9);self.x=(x-self.xm)/self.xs;k=np.exp(-cdist(self.x,self.x,'sqeuclidean')/32);k.flat[::len(x)+1]+=1e-4+1e-8;self.c=cho_factor(k,lower=True);self.alpha=cho_solve(self.c,(y-self.ym)/self.ys)
 def predict(self,x):
  k=np.exp(-cdist((x-self.xm)/self.xs,self.x,'sqeuclidean')/32);v=solve_triangular(self.c[0],k.T,lower=True,check_finite=False);return self.ym+self.ys*(k@self.alpha),self.ys*np.sqrt(np.maximum(1.-np.sum(v*v,axis=0),1e-12))
def features(z,e):return np.concatenate((z[...,e[0],:],z[...,e[1],:]),-1).reshape(-1,40)
def perturb(z,r,factor=1.):
 z=z.copy();shape=z.shape[:-1];z[...,:6]+=r.normal(size=z[...,:6].shape)*np.array([.1]*3+[.12]*3)*factor;R=Rotation.from_rotvec(r.normal(0,.025*factor,(int(np.prod(shape)),3))).as_matrix().reshape(shape+(3,3));z[...,6:15]=(z[...,6:15].reshape(shape+(3,3))@R).reshape(shape+(9,));z[...,15:]+=r.normal(size=z[...,15:].shape)*np.array([.04]*3+[.35,.7])*factor;return z
def fit(z,m,J,L,e):
 X=np.concatenate((z,perturb(z,np.random.default_rng(19))));Y=barriers(X,m,J,L,e)[...,4]-barriers(X,m,J,law(len(m),scale=0),e)[...,4];return [GP(features(X,ed),Y[:,k]) for k,ed in enumerate(e)]
def predict(g,z,e):
 a=[gp.predict(features(z,ed)) for gp,ed in zip(g,e)];return np.stack([x[0] for x in a],-1),np.stack([x[1] for x in a],-1)
