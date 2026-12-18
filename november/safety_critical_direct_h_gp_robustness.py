"""GP-robustness companion simulation for the direct-h fourth-order HOCBF-QP.

Training is offline on a separate deterministic trajectory with small state
perturbations.  The closed-loop evaluation then uses smooth unknown force and
torque perturbations.  The GP learns the scalar fourth-order residual delta_ij^(4),
not the force model.
"""
from __future__ import annotations
import importlib.util,sys
from pathlib import Path
from time import perf_counter
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,RBF,WhiteKernel
from scipy.optimize import minimize,LinearConstraint,Bounds

HERE=Path(__file__).resolve().parent

def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m
g=load('geom',str(HERE/'safety_critical_direct_h_geometry_study.py'))
dmod=load('distmod',str(HERE/'gp_residual_probe.py'))

BETA_SQRT=4.0  # sqrt(beta): fixed before the disturbed closed-loop run
TRAIN_STRIDE=20 # 0.1 s base spacing
JITTER_PER_BASE=1
RBF_LENGTH=4.0
RNG=np.random.default_rng(19)

# ---------------- GP feature / training ----------------
def one_feature(s):
    p,v,R,Om,f,q=s
    return np.r_[p,v,R.reshape(-1),Om,f,q]
def pair_feature(si,sj): return np.r_[one_feature(si),one_feature(sj)]
def exp_so3(phi):
    a=np.linalg.norm(phi)
    if a<1e-12:return np.eye(3)
    K=g.hat(phi/a);return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K

def jitter_state(s):
    p,v,R,Om,f,q=s
    pp=p+RNG.normal(0,.10,3)
    vv=v+RNG.normal(0,.12,3)
    RR=g.project_to_so3(exp_so3(RNG.normal(0,.025,3))@R)
    OO=Om+RNG.normal(0,.04,3)
    ff=float(np.clip(f+RNG.normal(0,.35),g.P.fmin+.2,g.P.fmax-.2))
    qq=float(q+RNG.normal(0,.7))
    return pp,vv,RR,OO,ff,qq

def get_state(base,k,i):
    return (base['p'][k,i],base['v'][k,i],base['R'][k,i],base['Omega'][k,i],base['f'][k,i],base['q'][k,i])

def train_gps():
    base=g.run_fourth_order()
    idx=np.arange(0,len(base['t']),TRAIN_STRIDE)
    models=[]
    for rr,(i,j) in enumerate(g.E):
        X=[];Y=[]
        for k in idx:
            si=get_state(base,k,i);sj=get_state(base,k,j)
            X.append(pair_feature(si,sj));Y.append(dmod.delta(i,j,si,sj))
            for _ in range(JITTER_PER_BASE):
                sii=jitter_state(si);sjj=jitter_state(sj)
                X.append(pair_feature(sii,sjj));Y.append(dmod.delta(i,j,sii,sjj))
        X=np.asarray(X);Y=np.asarray(Y)
        scaler=StandardScaler().fit(X);Xs=scaler.transform(X)
        kernel=ConstantKernel(1.0,constant_value_bounds='fixed')*RBF(RBF_LENGTH,length_scale_bounds='fixed')+WhiteKernel(1e-4,noise_level_bounds='fixed')
        gp=GaussianProcessRegressor(kernel=kernel,alpha=1e-8,normalize_y=True,optimizer=None).fit(Xs,Y)
        models.append((scaler,gp))
        print(f'GP edge {i+1}{j+1}: n={len(Y)}, target range [{Y.min():.2f},{Y.max():.2f}], std={Y.std():.2f}')
    return models

def predict(models,rr,si,sj):
    sc,gp=models[rr];x=sc.transform(pair_feature(si,sj).reshape(1,-1));mu,std=gp.predict(x,return_std=True)
    return float(mu[0]),float(std[0])

# ---------------- true disturbed plant ----------------
def deriv_true(y,w):
    dy=np.zeros_like(y)
    for i in range(g.N):
        p,v,Rr,Om,f,q=g.unpack(y,i);R=g.project_to_so3(Rr);nu=w[4*i];tau=w[4*i+1:4*i+4];k=i*g.D
        DF=dmod.df(i,p,v);DT=dmod.dtau(i,p,v,R,Om)
        dy[k:k+3]=v
        dy[k+3:k+6]=(f*(R@g.e3)+g.P.m*g.gravity+DF)/g.P.m
        dy[k+6:k+15]=(R@g.hat(Om)).reshape(-1)
        dy[k+15:k+18]=g.Jinv@(tau+DT-np.cross(Om,g.J@Om))
        dy[k+18]=q;dy[k+19]=nu
    return dy

def rk4_true(y,w):
    k1=deriv_true(y,w);k2=deriv_true(y+.5*g.dt*k1,w);k3=deriv_true(y+.5*g.dt*k2,w);k4=deriv_true(y+g.dt*k3,w)
    yn=y+g.dt*(k1+2*k2+2*k3+k4)/6
    for i in range(g.N):
        k=i*g.D;yn[k+6:k+15]=g.project_to_so3(yn[k+6:k+15].reshape(3,3)).reshape(-1)
    return yn

# ---------------- robust QP ----------------
def build_robust(y,models):
    states=[]
    for i in range(g.N):
        p,v,Rr,Om,f,q=g.unpack(y,i);states.append((p,v,g.project_to_so3(Rr),Om,f,q))
    A=np.zeros((g.M,4*g.N));rhs=np.zeros(g.M);terms=[];mus=[];stds=[];rhos=[];dtrue=[]
    for rr,(i,j) in enumerate(g.E):
        z=g.fourth_order_terms(states[i],states[j]);terms.append(z);Ap=z['A']
        mu,std=predict(models,rr,states[i],states[j]);rho=abs(mu)+BETA_SQRT*std;delta=dmod.delta(i,j,states[i],states[j])
        A[rr,4*i]=Ap[0];A[rr,4*j]=Ap[1];A[rr,4*i+1:4*i+4]=Ap[2:5];A[rr,4*j+1:4*j+4]=Ap[5:8]
        rhs[rr]=rho-z['ell'];mus.append(mu);stds.append(std);rhos.append(rho);dtrue.append(delta)
    lb=np.full(4*g.N,-1.);ub=np.full(4*g.N,1.)
    for i,s in enumerate(states):
        f=s[4];q=s[5]
        lo=-(g.P.kf1+g.P.kf2)*q-g.P.kf1*g.P.kf2*(f-g.P.fmin)
        hi=-(g.P.kf1+g.P.kf2)*q+g.P.kf1*g.P.kf2*(g.P.fmax-f)
        lb[4*i]=max(lo,-g.P.numax)/g.P.numax;ub[4*i]=min(hi,g.P.numax)/g.P.numax
    return states,A,rhs,lb,ub,terms,np.asarray(mus),np.asarray(stds),np.asarray(rhos),np.asarray(dtrue)

def solve(t,y,models,uprev=None):
    states,A,rhs,lb,ub,terms,mu,std,rho,delta=build_robust(y,models)
    if np.any(lb>ub):return None,dict(reason='Wa_empty'),0.
    wnom=np.zeros(4*g.N)
    for i,s in enumerate(states):
        _,nu,tau=g.nominal_extended(i,t,*s);wnom[4*i]=nu;wnom[4*i+1:4*i+4]=tau
    unom=np.linalg.solve(g.Sglob,wnom);unom=np.minimum(np.maximum(unom,lb),ub);AS=A@g.Sglob
    Gamma=g.maxmin_box(AS,rhs,lb,ub)
    if Gamma < -1e-7:return None,dict(reason='aggregate_infeasible',Gamma=Gamma),0.
    info=dict(states=states,A=A,rhs=rhs,lb=lb,ub=ub,terms=terms,mu=mu,std=std,rho=rho,delta=delta,Gamma=Gamma,wnom=wnom)
    if np.min(AS@unom-rhs)>=-1e-10:
        info['slack']=AS@unom-rhs;return g.Sglob@unom,info,0.
    x0=unom if uprev is None else np.minimum(np.maximum(uprev,lb),ub)
    fun=lambda u:.5*np.sum((u-unom)**2);jac=lambda u:u-unom
    t0=perf_counter();res=minimize(fun,x0,jac=jac,bounds=Bounds(lb,ub),constraints=[LinearConstraint(AS,rhs,np.inf)],method='SLSQP',options={'ftol':1e-10,'maxiter':120});elapsed=perf_counter()-t0
    if (not res.success) or np.min(AS@res.x-rhs)<-2e-6:return None,dict(reason='solver_fail',res=res,Gamma=Gamma),elapsed
    info['slack']=AS@res.x-rhs;return g.Sglob@res.x,info,elapsed

def run(models):
    ts=np.arange(0,g.T+g.dt/2,g.dt);y=g.init();up=None
    keys=['t','p','dist','eta','f','q','nu','tau','Gamma','rho','mu','std','delta','coverage_ratio','true_eta4','robust_slack','qp_time']
    out={k:[] for k in keys};fail=None
    for kk,t in enumerate(ts):
        w,info,qt=solve(t,y,models,up)
        if w is None:fail=dict(k=kk,t=t,info=info);print('FAIL',fail);break
        up=np.linalg.solve(g.Sglob,w);states=info['states'];terms=info['terms']
        out['t'].append(t);out['p'].append(np.array([s[0] for s in states]));out['f'].append(np.array([s[4] for s in states]));out['q'].append(np.array([s[5] for s in states]));out['nu'].append(np.array([w[4*i] for i in range(g.N)]));out['tau'].append(np.array([w[4*i+1:4*i+4] for i in range(g.N)]));out['Gamma'].append(info['Gamma']);out['rho'].append(info['rho']);out['mu'].append(info['mu']);out['std'].append(info['std']);out['delta'].append(info['delta']);out['coverage_ratio'].append(np.abs(info['delta']-info['mu'])/(BETA_SQRT*info['std']+1e-12));out['robust_slack'].append(info['slack']);out['qp_time'].append(qt)
        dd=[];eta=[];trueeta=[]
        for rr,(i,j) in enumerate(g.E):
            z=terms[rr];dd.append(np.linalg.norm(states[i][0]-states[j][0]));eta.append([z['h'],z['eta1'],z['eta2'],z['eta3']]);trueeta.append(z['ell']+info['A'][rr]@w+info['delta'][rr])
        out['dist'].append(dd);out['eta'].append(eta);out['true_eta4'].append(trueeta)
        if kk<len(ts)-1:y=rk4_true(y,w)
    for k in out:out[k]=np.asarray(out[k])
    out['fail']=fail;return out

def summarize(o):
    print('\n=== GP robust disturbed run ===')
    print('completed',o['fail'] is None)
    print('min distance',np.min(o['dist']))
    print('min eta0..3',np.min(o['eta'],axis=(0,1)))
    print('min true eta4',np.min(o['true_eta4']))
    print('min Gamma_ext robust',np.min(o['Gamma']))
    print('max empirical GP coverage ratio |delta-mu|/(4 sigma)',np.max(o['coverage_ratio']))
    print('coverage fraction',np.mean(o['coverage_ratio']<=1.0))
    print('max |delta|',np.max(np.abs(o['delta'])),'max rho',np.max(o['rho']))
    print('f range',np.min(o['f']),np.max(o['f']),'max |q|',np.max(np.abs(o['q'])),'max |nu|',np.max(np.abs(o['nu'])),'max |tau|',np.max(np.abs(o['tau'])))
    tt=1e3*o['qp_time'];print('QP ms mean/p95/max',np.mean(tt),np.percentile(tt,95),np.max(tt))

def plots(o):
    fig,ax=plt.subplots(figsize=(7,4.3));
    for rr,(i,j) in enumerate(g.E):ax.plot(o['t'],np.abs(o['delta'][:,rr]-o['mu'][:,rr]),label=fr'$|\delta_{{{i+1}{j+1}}}-\mu_{{{i+1}{j+1}}}|$');ax.plot(o['t'],BETA_SQRT*o['std'][:,rr],'--',lw=1.2)
    ax.set_xlabel('time [s]');ax.set_ylabel('GP residual error / envelope');ax.grid(alpha=.25);ax.legend(fontsize=8,ncol=2);fig.tight_layout();fig.savefig(HERE/'gp_residual_envelope.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.3));ax.plot(o['t'],np.min(o['dist'],axis=1),label='minimum distance');ax.axhline(g.dmin,ls='--',label=r'$d_{min}$');ax.set_xlabel('time [s]');ax.set_ylabel('distance [m]');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(HERE/'gp_robust_distance.png',dpi=220);plt.close(fig)

def main():
    models=train_gps();o=run(models);summarize(o);plots(o);np.savez(HERE/'gp_robust_results.npz',**{k:v for k,v in o.items() if k!='fail'})

if __name__=='__main__':main()
