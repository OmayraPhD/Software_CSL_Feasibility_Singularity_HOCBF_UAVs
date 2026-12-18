"""
Geometry/feasibility simulation for
"Feasibility and Singularity in High-Order Safety-Critical Control for Quadrotor UAVs".

Three complementary runs on the same crossing geometry:
  1) nominal geometric controller (no safety filter),
  2) bounded-thrust second-order HOCBF-QP,
  3) proposed direct-h fourth-order torque-aware HOCBF-QP.

This script deliberately uses ZERO model uncertainty.  The GP robustness run is
kept separate so that pairwise singularity and aggregate infeasibility are not
confounded by learning error.

Frozen physical bounds:
  f in [1,25] N,
  |nu| <= 100 N/s^2,
  |tau_k| <= 2.5 N m.

Frozen HOCBF gains for this study:
  alpha_k(s)=8 s for collision HOCBFs,
  alpha_f,1(s)=alpha_f,2(s)=4 s for thrust-state HOCBFs.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, LinearConstraint, Bounds, linprog

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------
def hat(x):
    x=np.asarray(x,float).reshape(3)
    return np.array([[0.,-x[2],x[1]],[x[2],0.,-x[0]],[-x[1],x[0],0.]])

def vee(X):
    return np.array([X[2,1],X[0,2],X[1,0]],float)

def project_to_so3(R):
    U,_,Vt=np.linalg.svd(R); Rp=U@Vt
    if np.linalg.det(Rp)<0:
        U[:,-1]*=-1.; Rp=U@Vt
    return Rp

# ---------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------
@dataclass(frozen=True)
class Params:
    m: float=1.30
    g0: float=9.81
    kp: float=4.5
    kv: float=3.4
    kR: float=7.0
    kOmega: float=0.85
    fmin: float=1.0
    fmax: float=25.0
    numax: float=100.0
    taumax: float=2.5
    # nominal extended thrust tracking
    kfp: float=25.0
    kfq: float=10.0
    # collision HOCBF alpha_k(s)=kh*s
    kh: float=8.0
    # thrust-state HOCBFs
    kf1: float=4.0
    kf2: float=4.0
P=Params()
J=np.diag([.022,.022,.040]); Jinv=np.linalg.inv(J)
e3=np.array([0.,0.,1.]); gravity=np.array([0.,0.,-P.g0])
N=3; E=tuple(combinations(range(N),2)); M=len(E)
T=10.; dt=.005; dmin=.8; crossing_time=5.; transition_half_width=2.

# Slight lateral offset makes nominal closest approach 0.30 m instead of an
# exactly collinear head-on collision.  This lets the torque-aware filter steer
# the pair around one another rather than deadlock them at d_min.
P_START=np.array([[-2.5,-.15,1.5],[2.5,.15,1.5],[0.,-2.5,2.4]])
P_GOAL=np.array([[2.5,-.15,1.5],[-2.5,.15,1.5],[0.,2.5,2.4]])

Sblock=np.diag([P.numax,P.taumax,P.taumax,P.taumax])
Sglob=np.kron(np.eye(N),Sblock)
Spair=np.diag([P.numax,P.numax,P.taumax,P.taumax,P.taumax,P.taumax,P.taumax,P.taumax])

# ---------------------------------------------------------------------
# Reference and nominal geometric tracking
# ---------------------------------------------------------------------
def smooth_step(t):
    t0=crossing_time-transition_half_width
    tf=crossing_time+transition_half_width
    Tr=tf-t0
    if t<=t0: return 0.,0.,0.
    if t>=tf: return 1.,0.,0.
    u=(t-t0)/Tr
    s=10*u**3-15*u**4+6*u**5
    sd=(30*u**2-60*u**3+30*u**4)/Tr
    sdd=(60*u-180*u**2+120*u**3)/Tr**2
    return s,sd,sdd

def reference(i,t):
    s,sd,sdd=smooth_step(t); dp=P_GOAL[i]-P_START[i]
    return P_START[i]+s*dp, sd*dp, sdd*dp

def desired_rotation(F,R):
    n=np.linalg.norm(F); b3=R@e3 if n<1e-10 else F/n
    b1c=np.array([1.,0.,0.]); cr=np.cross(b3,b1c)
    if np.linalg.norm(cr)<1e-9:
        b1c=np.array([0.,1.,0.]); cr=np.cross(b3,b1c)
    b2=cr/np.linalg.norm(cr); b1=np.cross(b2,b3)
    return project_to_so3(np.column_stack((b1,b2,b3)))

def nominal_force_torque(i,t,p,v,R,Omega):
    pd,vd,ad=reference(i,t)
    F=P.m*(ad-P.kp*(p-pd)-P.kv*(v-vd)-gravity)
    Rd=desired_rotation(F,R)
    eR=.5*vee(Rd.T@R-R.T@Rd)
    tau=-P.kR*eR-P.kOmega*Omega+np.cross(Omega,J@Omega)
    fcmd=float(np.clip(F@(R@e3),P.fmin,P.fmax))
    return fcmd,tau

def nominal_extended(i,t,p,v,R,Omega,f,q):
    fcmd,tau=nominal_force_torque(i,t,p,v,R,Omega)
    nu=P.kfp*(fcmd-f)-P.kfq*q
    return fcmd,nu,tau

# ---------------------------------------------------------------------
# Pairwise rows and direct-h HOCBF terms
# ---------------------------------------------------------------------
def B_pair(p_i,p_j,R_i,R_j):
    p=p_i-p_j
    return 2*np.array([p@(R_i@e3)/P.m,-p@(R_j@e3)/P.m])

def A_ext_pair(p_i,p_j,R_i,R_j,f_i,f_j):
    p=p_i-p_j
    return 2*np.r_[p@(R_i@e3)/P.m,
                   -p@(R_j@e3)/P.m,
                   -(f_i/P.m)*(p@R_i@hat(e3)@Jinv),
                   +(f_j/P.m)*(p@R_j@hat(e3)@Jinv)]

def second_order_row(p_i,v_i,R_i,p_j,v_j,R_j):
    p=p_i-p_j; v=v_i-v_j
    h=float(p@p-dmin**2); h1=float(2*p@v)
    B=B_pair(p_i,p_j,R_i,R_j)
    c=float(2*v@v+2*P.kh*h1+P.kh**2*h)
    return h,h1,B,-c

def fourth_order_terms(si,sj):
    p_i,v_i,R_i,Om_i,f_i,q_i=si
    p_j,v_j,R_j,Om_j,f_j,q_j=sj
    p=p_i-p_j; v=v_i-v_j
    zi=R_i@e3; zj=R_j@e3
    zd_i=-R_i@hat(e3)@Om_i; zd_j=-R_j@hat(e3)@Om_j
    dz_i=-R_i@hat(Om_i)@hat(e3)@Om_i + R_i@hat(e3)@Jinv@np.cross(Om_i,J@Om_i)
    dz_j=-R_j@hat(Om_j)@hat(e3)@Om_j + R_j@hat(e3)@Jinv@np.cross(Om_j,J@Om_j)
    a=(f_i*zi-f_j*zj)/P.m
    adot=(q_i*zi+f_i*zd_i-q_j*zj-f_j*zd_j)/P.m
    add0=(2*q_i*zd_i+f_i*dz_i-2*q_j*zd_j-f_j*dz_j)/P.m
    h=float(p@p-dmin**2)
    h1=float(2*p@v)
    h2=float(2*v@v+2*p@a)
    h3=float(6*v@a+2*p@adot)
    h4d=float(6*a@a+8*v@adot+2*p@add0)
    k=P.kh
    eta1=h1+k*h
    eta2=h2+2*k*h1+k*k*h
    eta3=h3+3*k*h2+3*k*k*h1+k**3*h
    ell=h4d+4*k*h3+6*k*k*h2+4*k**3*h1+k**4*h
    A=A_ext_pair(p_i,p_j,R_i,R_j,f_i,f_j)
    return dict(h=h,h1=h1,h2=h2,h3=h3,eta1=eta1,eta2=eta2,eta3=eta3,ell=ell,A=A)

# ---------------------------------------------------------------------
# Generic exact max-min margin for a box
# ---------------------------------------------------------------------
def maxmin_box(A,r,lb,ub):
    n=A.shape[1]; m=A.shape[0]
    c=np.r_[np.zeros(n),-1.]
    Aub=np.hstack([-A,np.ones((m,1))])
    sol=linprog(c,A_ub=Aub,b_ub=-r,bounds=list(zip(lb,ub))+[(None,None)],method='interior-point')
    if not sol.success: return np.nan
    return float(sol.x[-1])

def individual_box_margins(A,r,lb,ub):
    out=[]
    for row,rr in zip(A,r):
        x=np.where(row>=0,ub,lb)
        out.append(float(row@x-rr))
    return np.asarray(out)

# ---------------------------------------------------------------------
# Nominal direct-thrust run
# ---------------------------------------------------------------------
D0=18
def unpack0(y,i):
    k=i*D0
    return y[k:k+3],y[k+3:k+6],y[k+6:k+15].reshape(3,3),y[k+15:k+18]
def init0():
    blocks=[]
    for i in range(N):
        p,v,_=reference(i,0.); blocks.append(np.r_[p,v,np.eye(3).reshape(-1),np.zeros(3)])
    return np.concatenate(blocks)
def deriv0(y,f,tau):
    dy=np.zeros_like(y)
    for i in range(N):
        p,v,Rr,Om=unpack0(y,i);R=project_to_so3(Rr)
        k=i*D0
        dy[k:k+3]=v
        dy[k+3:k+6]=(f[i]*(R@e3)+P.m*gravity)/P.m
        dy[k+6:k+15]=(R@hat(Om)).reshape(-1)
        dy[k+15:k+18]=Jinv@(tau[i]-np.cross(Om,J@Om))
    return dy
def rk4_0(y,f,tau):
    k1=deriv0(y,f,tau);k2=deriv0(y+.5*dt*k1,f,tau);k3=deriv0(y+.5*dt*k2,f,tau);k4=deriv0(y+dt*k3,f,tau)
    yn=y+dt*(k1+2*k2+2*k3+k4)/6
    for i in range(N):
        k=i*D0;yn[k+6:k+15]=project_to_so3(yn[k+6:k+15].reshape(3,3)).reshape(-1)
    return yn

def run_nominal():
    ts=np.arange(0,T+dt/2,dt); nt=len(ts); y=init0()
    pH=np.zeros((nt,N,3));RH=np.zeros((nt,N,3,3));vH=np.zeros((nt,N,3));fH=np.zeros((nt,N));tauH=np.zeros((nt,N,3))
    dist=np.zeros((nt,M));gth=np.zeros((nt,M));gext=np.zeros((nt,M));Gth=np.zeros(nt);ind=np.zeros((nt,M));proj=np.zeros((nt,M,2))
    for kk,t in enumerate(ts):
        states=[];f=np.zeros(N);tau=np.zeros((N,3))
        for i in range(N):
            p,v,Rr,Om=unpack0(y,i);R=project_to_so3(Rr);states.append((p,v,R,Om));f[i],tau[i]=nominal_force_torque(i,t,p,v,R,Om)
            pH[kk,i]=p;vH[kk,i]=v;RH[kk,i]=R;fH[kk,i]=f[i];tauH[kk,i]=tau[i]
        B=np.zeros((M,N));r=np.zeros(M)
        for rr,(i,j) in enumerate(E):
            h,h1,Bij,rj=second_order_row(*states[i][:3],*states[j][:3]) if False else second_order_row(states[i][0],states[i][1],states[i][2],states[j][0],states[j][1],states[j][2])
            B[rr,i]=Bij[0];B[rr,j]=Bij[1];r[rr]=rj
            pij=states[i][0]-states[j][0];dist[kk,rr]=np.linalg.norm(pij);gth[kk,rr]=np.linalg.norm(Bij)
            A=A_ext_pair(states[i][0],states[j][0],states[i][2],states[j][2],f[i],f[j]);gext[kk,rr]=np.linalg.norm(A@Spair)
            proj[kk,rr]=[pij@(states[i][2]@e3),pij@(states[j][2]@e3)]
        Gth[kk]=maxmin_box(B,r,np.full(N,P.fmin),np.full(N,P.fmax)); ind[kk]=individual_box_margins(B,r,np.full(N,P.fmin),np.full(N,P.fmax))
        if kk<nt-1:y=rk4_0(y,f,tau)
    return dict(t=ts,p=pH,v=vH,R=RH,f=fH,tau=tauH,dist=dist,gamma_th=gth,gamma_ext=gext,Gamma_th=Gth,individual=ind,proj=proj)

# ---------------------------------------------------------------------
# Second-order thrust-only HOCBF-QP run (stops at first infeasible step)
# ---------------------------------------------------------------------
def solve_second_qp(states,t):
    fn=np.zeros(N);tau=np.zeros((N,3));B=np.zeros((M,N));r=np.zeros(M)
    for i,s in enumerate(states): fn[i],tau[i]=nominal_force_torque(i,t,*s)
    for rr,(i,j) in enumerate(E):
        _,_,Bij,rj=second_order_row(states[i][0],states[i][1],states[i][2],states[j][0],states[j][1],states[j][2]);B[rr,i]=Bij[0];B[rr,j]=Bij[1];r[rr]=rj
    G=maxmin_box(B,r,np.full(N,P.fmin),np.full(N,P.fmax)); inds=individual_box_margins(B,r,np.full(N,P.fmin),np.full(N,P.fmax))
    if G < -1e-8: return None,tau,B,r,G,inds,0.0
    if np.min(B@fn-r)>=-1e-10: return fn,tau,B,r,G,inds,0.0
    fun=lambda f:.5*np.sum(((f-fn)/(P.fmax-P.fmin))**2)
    jac=lambda f:(f-fn)/(P.fmax-P.fmin)**2
    t0=perf_counter()
    res=minimize(fun,np.clip(fn,P.fmin,P.fmax),jac=jac,bounds=Bounds(np.full(N,P.fmin),np.full(N,P.fmax)),constraints=[LinearConstraint(B,r,np.inf)],method='SLSQP',options={'ftol':1e-11,'maxiter':100})
    elapsed=perf_counter()-t0
    if (not res.success) or np.min(B@res.x-r)<-1e-6: return None,tau,B,r,G,inds,elapsed
    return res.x,tau,B,r,G,inds,elapsed

def run_second_order():
    ts=np.arange(0,T+dt/2,dt);y=init0(); records=[];fail=None
    for kk,t in enumerate(ts):
        states=[]
        for i in range(N):
            p,v,Rr,Om=unpack0(y,i);states.append((p,v,project_to_so3(Rr),Om))
        f,tau,B,r,G,inds,qt=solve_second_qp(states,t)
        d=np.array([np.linalg.norm(states[i][0]-states[j][0]) for i,j in E])
        gamma=np.linalg.norm(B,axis=1)
        records.append((t,d,gamma,G,inds,qt,np.nan if f is None else np.max(np.abs(f))))
        if f is None:
            fail=dict(index=kk,time=t,dist=d,gamma=gamma,Gamma=G,individual=inds,B=B,r=r)
            break
        if kk<len(ts)-1:y=rk4_0(y,f,tau)
    return dict(records=records,fail=fail)

# ---------------------------------------------------------------------
# Proposed direct-h fourth-order run
# ---------------------------------------------------------------------
D=20
def unpack(y,i):
    k=i*D
    return y[k:k+3],y[k+3:k+6],y[k+6:k+15].reshape(3,3),y[k+15:k+18],float(y[k+18]),float(y[k+19])
def init():
    blocks=[]
    for i in range(N):
        p,v,_=reference(i,0.);blocks.append(np.r_[p,v,np.eye(3).reshape(-1),np.zeros(3),P.m*P.g0,0.])
    return np.concatenate(blocks)

def build_fourth(y):
    states=[]
    for i in range(N):
        p,v,Rr,Om,f,q=unpack(y,i);states.append((p,v,project_to_so3(Rr),Om,f,q))
    A=np.zeros((M,4*N));r=np.zeros(M);terms=[]
    for rr,(i,j) in enumerate(E):
        z=fourth_order_terms(states[i],states[j]);terms.append(z);Ap=z['A']
        A[rr,4*i]=Ap[0];A[rr,4*j]=Ap[1];A[rr,4*i+1:4*i+4]=Ap[2:5];A[rr,4*j+1:4*j+4]=Ap[5:8];r[rr]=-z['ell']
    lb=np.full(4*N,-1.);ub=np.full(4*N,1.)
    for i,s in enumerate(states):
        f=s[4];q=s[5]
        lo=-(P.kf1+P.kf2)*q-P.kf1*P.kf2*(f-P.fmin)
        hi=-(P.kf1+P.kf2)*q+P.kf1*P.kf2*(P.fmax-f)
        lb[4*i]=max(lo,-P.numax)/P.numax;ub[4*i]=min(hi,P.numax)/P.numax
    return states,A,r,lb,ub,terms

def solve_fourth_qp(t,y,u_prev=None):
    states,A,r,lb,ub,terms=build_fourth(y)
    if np.any(lb>ub): return None,dict(reason='Wa_empty',states=states,A=A,r=r,lb=lb,ub=ub,terms=terms),0.
    wnom=np.zeros(4*N)
    for i,s in enumerate(states):
        _,nu,tau=nominal_extended(i,t,*s);wnom[4*i]=nu;wnom[4*i+1:4*i+4]=tau
    unom=np.linalg.solve(Sglob,wnom);unom=np.minimum(np.maximum(unom,lb),ub);AS=A@Sglob
    G=maxmin_box(AS,r,lb,ub)
    if G < -1e-7: return None,dict(reason='aggregate_infeasible',states=states,A=A,r=r,lb=lb,ub=ub,terms=terms,Gamma=G),0.
    if np.min(AS@unom-r)>=-1e-10:
        return Sglob@unom,dict(states=states,A=A,r=r,lb=lb,ub=ub,terms=terms,Gamma=G,slack=AS@unom-r,wnom=wnom),0.
    x0=unom if u_prev is None else np.minimum(np.maximum(u_prev,lb),ub)
    fun=lambda u:.5*np.sum((u-unom)**2);jac=lambda u:u-unom
    t0=perf_counter();res=minimize(fun,x0,jac=jac,bounds=Bounds(lb,ub),constraints=[LinearConstraint(AS,r,np.inf)],method='SLSQP',options={'ftol':1e-10,'maxiter':120});elapsed=perf_counter()-t0
    if (not res.success) or np.min(AS@res.x-r)<-2e-6:
        return None,dict(reason='solver_fail',res=res,states=states,A=A,r=r,lb=lb,ub=ub,terms=terms,Gamma=G),elapsed
    return Sglob@res.x,dict(states=states,A=A,r=r,lb=lb,ub=ub,terms=terms,Gamma=G,slack=AS@res.x-r,wnom=wnom),elapsed

def deriv(y,w):
    dy=np.zeros_like(y)
    for i in range(N):
        p,v,Rr,Om,f,q=unpack(y,i);R=project_to_so3(Rr);nu=w[4*i];tau=w[4*i+1:4*i+4];k=i*D
        dy[k:k+3]=v;dy[k+3:k+6]=(f*(R@e3)+P.m*gravity)/P.m;dy[k+6:k+15]=(R@hat(Om)).reshape(-1);dy[k+15:k+18]=Jinv@(tau-np.cross(Om,J@Om));dy[k+18]=q;dy[k+19]=nu
    return dy

def rk4(y,w):
    k1=deriv(y,w);k2=deriv(y+.5*dt*k1,w);k3=deriv(y+.5*dt*k2,w);k4=deriv(y+dt*k3,w);yn=y+dt*(k1+2*k2+2*k3+k4)/6
    for i in range(N):
        k=i*D;yn[k+6:k+15]=project_to_so3(yn[k+6:k+15].reshape(3,3)).reshape(-1)
    return yn

def run_fourth_order():
    ts=np.arange(0,T+dt/2,dt);nt=len(ts);y=init();up=None
    out={k:[] for k in ['t','p','v','R','Omega','f','q','nu','tau','dist','h','eta','gamma_th','gamma_ext','Gamma_ext','slack','qp_time']};fail=None
    for kk,t in enumerate(ts):
        w,info,qt=solve_fourth_qp(t,y,up)
        if w is None: fail=dict(index=kk,time=t,info=info);break
        up=np.linalg.solve(Sglob,w);states=info['states'];terms=info['terms'];A=info['A']
        out['t'].append(t);out['p'].append(np.array([s[0] for s in states]));out['v'].append(np.array([s[1] for s in states]));out['R'].append(np.array([s[2] for s in states]));out['Omega'].append(np.array([s[3] for s in states]));out['f'].append(np.array([s[4] for s in states]));out['q'].append(np.array([s[5] for s in states]));out['nu'].append(np.array([w[4*i] for i in range(N)]));out['tau'].append(np.array([w[4*i+1:4*i+4] for i in range(N)]));out['qp_time'].append(qt);out['Gamma_ext'].append(info['Gamma']);out['slack'].append(info['slack'])
        dd=[];hh=[];eta=[];gt=[];ge=[]
        for rr,(i,j) in enumerate(E):
            dd.append(np.linalg.norm(states[i][0]-states[j][0]));z=terms[rr];hh.append(z['h']);eta.append([z['h'],z['eta1'],z['eta2'],z['eta3']]);gt.append(np.linalg.norm(B_pair(states[i][0],states[j][0],states[i][2],states[j][2])));ge.append(np.linalg.norm(z['A']@Spair))
        out['dist'].append(dd);out['h'].append(hh);out['eta'].append(eta);out['gamma_th'].append(gt);out['gamma_ext'].append(ge)
        if kk<nt-1:y=rk4(y,w)
    for k in out:out[k]=np.asarray(out[k])
    out['fail']=fail
    return out

# ---------------------------------------------------------------------
# Summaries / plots
# ---------------------------------------------------------------------
def summarize(nom,s2,p4):
    print('\n=== Geometry and feasibility study ===')
    print(f'collision gains alpha_k(s) = {P.kh:g} s')
    print(f'f=[{P.fmin:g},{P.fmax:g}] N, |nu|<={P.numax:g} N/s^2, |tau_k|<={P.taumax:g} N m')
    k=int(np.argmin(nom['dist'])); rr=k%M; kt=k//M
    print(f'Nominal global min distance: {nom["dist"][kt,rr]:.6f} m at t={nom["t"][kt]:.3f} s')
    # collective-only nominal state
    mask=(nom['Gamma_th']<0)&(np.min(nom['individual'],axis=1)>0)
    if np.any(mask):
        ids=np.flatnonzero(mask);kc=ids[np.argmin(nom['Gamma_th'][ids])]
        print('Collective-only nominal sample:')
        print(f'  t={nom["t"][kc]:.3f} s, Gamma_th={nom["Gamma_th"][kc]:.6f}')
        print(f'  individual margins={nom["individual"][kc]}')
        print(f'  gamma_th={nom["gamma_th"][kc]}')
    # safe-side near-singular sample edge12
    safe=(nom['dist'][:,0]>=dmin)&(nom['t']<=crossing_time)
    ids=np.flatnonzero(safe);ks=ids[np.argmin(np.abs(nom['dist'][ids,0]-dmin))]
    print('Nominal safe-side edge (1,2) near d_min:')
    print(f'  t={nom["t"][ks]:.3f}, d12={nom["dist"][ks,0]:.6f}, gamma_th={nom["gamma_th"][ks,0]:.6e}, gamma_ext,S={nom["gamma_ext"][ks,0]:.6e}')
    if s2['fail']:
        f=s2['fail'];print('Second-order HOCBF-QP first infeasible step:')
        print(f'  t={f["time"]:.3f} s, min d={np.min(f["dist"]):.6f} m, Gamma_th={f["Gamma"]:.6f}')
        print(f'  gamma_th={f["gamma"]}, individual margins={f["individual"]}')
    print('Proposed direct-h fourth-order HOCBF-QP:')
    print(f'  completed={p4["fail"] is None}, min distance={np.min(p4["dist"]):.6f} m')
    print(f'  min eta_0..eta_3={np.min(p4["eta"],axis=(0,1))}')
    print(f'  min Gamma_ext={np.min(p4["Gamma_ext"]):.6f}, min HOCBF slack={np.min(p4["slack"]):.3e}')
    print(f'  f range=[{np.min(p4["f"]):.4f},{np.max(p4["f"]):.4f}] N; max |q|={np.max(np.abs(p4["q"])):.4f} N/s; max |nu|={np.max(np.abs(p4["nu"])):.4f} N/s^2; max |tau_k|={np.max(np.abs(p4["tau"])):.4f} N m')
    times=1e3*p4['qp_time'];print(f'  QP solve time [ms]: mean={np.mean(times):.4f}, p95={np.percentile(times,95):.4f}, max={np.max(times):.4f}')
    lower=2*dmin/P.m*min(P.numax,P.fmin*P.taumax/np.max(np.linalg.eigvalsh(J)))
    print(f'  theorem lower bound gamma_ext,S >= {lower:.6f}; observed min={np.min(p4["gamma_ext"]):.6f}')

def make_plots(nom,s2,p4):
    # 1: top-view trajectories
    fig,ax=plt.subplots(figsize=(6.6,5.0))
    for i in range(N):ax.plot(nom['p'][:,i,0],nom['p'][:,i,1],'--',lw=1.2,label=f'nominal UAV {i+1}' if i==0 else None);ax.plot(p4['p'][:,i,0],p4['p'][:,i,1],lw=2,label=f'proposed UAV {i+1}')
    ax.set_aspect('equal',adjustable='box');ax.set_xlabel('x [m]');ax.set_ylabel('y [m]');ax.grid(alpha=.25);ax.legend(ncol=2,fontsize=8);fig.tight_layout();fig.savefig(HERE/'geometry_trajectories.png',dpi=220);plt.close(fig)
    # 2: distance nominal/proposed + second failure marker
    fig,ax=plt.subplots(figsize=(7.0,4.2));ax.plot(nom['t'],np.min(nom['dist'],axis=1),label='nominal',lw=1.7);ax.plot(p4['t'],np.min(p4['dist'],axis=1),label='proposed',lw=2.0);ax.axhline(dmin,ls='--',lw=1.2,label=r'$d_{min}$')
    if s2['fail']:ax.axvline(s2['fail']['time'],ls=':',lw=1.3,label='2nd-order QP infeasible')
    ax.set_xlabel('time [s]');ax.set_ylabel('minimum distance [m]');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(HERE/'geometry_min_distance.png',dpi=220);plt.close(fig)
    # 3: effectiveness on nominal state, same geometry
    fig,ax=plt.subplots(figsize=(7.0,4.2));ax.semilogy(nom['t'],np.maximum(nom['gamma_th'][:,0],1e-8),label=r'$\gamma^{th}_{12}$',lw=2);ax.semilogy(nom['t'],nom['gamma_ext'][:,0],label=r'$\gamma^{ext,S}_{12}$',lw=2);ax.axvline(crossing_time,ls=':',lw=1);ax.set_xlabel('time [s]');ax.set_ylabel('input effectiveness');ax.grid(alpha=.25,which='both');ax.legend();fig.tight_layout();fig.savefig(HERE/'geometry_effectiveness_edge12.png',dpi=220);plt.close(fig)
    # 4: aggregate margins
    fig,ax=plt.subplots(figsize=(7.0,4.2));ax.plot(nom['t'],nom['Gamma_th'],label=r'$\Gamma_{th}^{rob}$ (nominal state)',lw=1.8);ax.plot(p4['t'],p4['Gamma_ext'],label=r'$\Gamma_{ext}^{rob}$ (proposed)',lw=1.8);ax.axhline(0,ls='--',lw=1.1);ax.set_xlabel('time [s]');ax.set_ylabel('aggregate margin');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(HERE/'geometry_aggregate_margins.png',dpi=220);plt.close(fig)
    # 5 controls
    fig,ax=plt.subplots(figsize=(7.0,4.2));ax.plot(p4['t'],np.max(np.abs(p4['nu']),axis=1),label=r'$\max_i|\nu_i|$');ax.plot(p4['t'],np.max(np.abs(p4['tau']),axis=(1,2)),label=r'$\max_{i,k}|\tau_{ik}|$');ax.set_xlabel('time [s]');ax.set_ylabel('control magnitude');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(HERE/'geometry_controls.png',dpi=220);plt.close(fig)

def save_npz(nom,p4):
    np.savez(HERE/'geometry_study_results.npz',nom_t=nom['t'],nom_p=nom['p'],nom_dist=nom['dist'],nom_gamma_th=nom['gamma_th'],nom_gamma_ext=nom['gamma_ext'],nom_Gamma_th=nom['Gamma_th'],nom_individual=nom['individual'],p4_t=p4['t'],p4_p=p4['p'],p4_dist=p4['dist'],p4_eta=p4['eta'],p4_gamma_th=p4['gamma_th'],p4_gamma_ext=p4['gamma_ext'],p4_Gamma_ext=p4['Gamma_ext'],p4_f=p4['f'],p4_q=p4['q'],p4_nu=p4['nu'],p4_tau=p4['tau'],p4_slack=p4['slack'],p4_qp_time=p4['qp_time'])

def main():
    nom=run_nominal();s2=run_second_order();p4=run_fourth_order();summarize(nom,s2,p4);make_plots(nom,s2,p4);save_npz(nom,p4)

if __name__=='__main__':main()
