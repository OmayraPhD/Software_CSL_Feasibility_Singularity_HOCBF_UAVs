import importlib.util,sys,numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent
p=str(HERE/'safety_critical_direct_h_geometry_study.py');sp=importlib.util.spec_from_file_location('g',p);g=importlib.util.module_from_spec(sp);sys.modules['g']=g;sp.loader.exec_module(g)

# small smooth linear disturbances, agent-specific
DP=np.array([
 [[ .035,.010,0.000],[-.005,.020,.004],[.004,0,.018]],
 [[-.030,.008,0.000],[ .006,-.018,.003],[-.003,0,.015]],
 [[ .020,-.006,.002],[ .004,.025,-.003],[.002,.003,-.020]],
])
DV=np.array([
 [[-.080,.010,0.000],[-.008,-.060,.004],[0,0,-.050]],
 [[-.070,-.008,0.000],[ .010,-.065,-.004],[0,0,-.045]],
 [[-.060,.005,0.000],[-.005,-.070,.006],[0,0,-.055]],
])
BF=np.array([[.08,-.04,.05],[-.06,.05,-.04],[.04,.03,.06]])
KT=np.array([
 [[-.008,.001,0],[0,-.009,.001],[0,0,-.006]],
 [[-.009,-.001,0],[.001,-.008,0],[0,0,-.006]],
 [[-.007,.001,0],[-.001,-.009,0],[0,0,-.005]],
])
BT=np.array([[.004,-.003,.002],[-.003,.004,-.002],[.002,.003,.003]])

def df(i,p,v): return DP[i]@p+DV[i]@v+BF[i]
def dtau(i,p,v,R,Om): return KT[i]@Om+BT[i]

def true_pair_terms(i,j,si,sj):
    p_i,v_i,R_i,Om_i,f_i,q_i=si; p_j,v_j,R_j,Om_j,f_j,q_j=sj
    p=p_i-p_j;v=v_i-v_j
    zi=R_i@g.e3;zj=R_j@g.e3
    zd_i=-R_i@g.hat(g.e3)@Om_i;zd_j=-R_j@g.hat(g.e3)@Om_j
    dz_ref_i=-R_i@g.hat(Om_i)@g.hat(g.e3)@Om_i+R_i@g.hat(g.e3)@g.Jinv@np.cross(Om_i,g.J@Om_i)
    dz_ref_j=-R_j@g.hat(Om_j)@g.hat(g.e3)@Om_j+R_j@g.hat(g.e3)@g.Jinv@np.cross(Om_j,g.J@Om_j)
    DFi=df(i,p_i,v_i);DFj=df(j,p_j,v_j)
    vdot_i=(f_i*zi+g.P.m*g.gravity+DFi)/g.P.m;vdot_j=(f_j*zj+g.P.m*g.gravity+DFj)/g.P.m
    dotDFi=DP[i]@v_i+DV[i]@vdot_i;dotDFj=DP[j]@v_j+DV[j]@vdot_j
    vddot_i=(q_i*zi+f_i*zd_i+dotDFi)/g.P.m;vddot_j=(q_j*zj+f_j*zd_j+dotDFj)/g.P.m
    ddotDFi=DP[i]@vdot_i+DV[i]@vddot_i;ddotDFj=DP[j]@vdot_j+DV[j]@vddot_j
    dz_true_i=dz_ref_i-R_i@g.hat(g.e3)@g.Jinv@dtau(i,p_i,v_i,R_i,Om_i)
    dz_true_j=dz_ref_j-R_j@g.hat(g.e3)@g.Jinv@dtau(j,p_j,v_j,R_j,Om_j)
    a=(f_i*zi+DFi-f_j*zj-DFj)/g.P.m
    adot=(q_i*zi+f_i*zd_i+dotDFi-q_j*zj-f_j*zd_j-dotDFj)/g.P.m
    add0=(2*q_i*zd_i+f_i*dz_true_i+ddotDFi-2*q_j*zd_j-f_j*dz_true_j-ddotDFj)/g.P.m
    h=float(p@p-g.dmin**2);h1=float(2*p@v);h2=float(2*v@v+2*p@a);h3=float(6*v@a+2*p@adot);h4=float(6*a@a+8*v@adot+2*p@add0);k=g.P.kh
    ell=h4+4*k*h3+6*k*k*h2+4*k**3*h1+k**4*h
    return ell

def delta(i,j,si,sj): return true_pair_terms(i,j,si,sj)-g.fourth_order_terms(si,sj)['ell']

if __name__=='__main__':
    o=g.run_fourth_order(); vals=[]
    for kk in range(0,len(o['t']),10):
        states=[(o['p'][kk,i],o['v'][kk,i],o['R'][kk,i],o['Omega'][kk,i],o['f'][kk,i],o['q'][kk,i]) for i in range(g.N)]
        vals.append([delta(i,j,states[i],states[j]) for i,j in g.E])
    a=np.array(vals)
    print('delta min',a.min(axis=0));print('delta max',a.max(axis=0));print('abs max',np.max(np.abs(a),axis=0));print('std',a.std(axis=0))
