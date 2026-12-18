"""Fit integral-observation GPs without analytic pointwise training labels.

Acquisition uses only the stored squared-distance barrier and reference
expression. Analytic residuals are used for evaluation, never for fitting.
Other logged states/inputs are treated as exact; this is not hardware validation.
"""
from pathlib import Path
import sys,json
import numpy as np
from numpy.polynomial import Polynomial
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve
from sklearn.preprocessing import StandardScaler
HERE=Path(__file__).resolve().parent
DATA=HERE
sys.path.insert(0,str(DATA))
import safety_critical_direct_h_gp_robustness as r
g=r.g
log=np.load(DATA/'original_gp_trajectory.npz')
nodes=np.load(DATA/'acquisition_nodes.npz')
evaluation=np.load(DATA/'nominal_training_trajectory.npz')
t=log['t'];tn=nodes['t'];wt=nodes['weights']
duration=1.;starts=np.arange(0.,9.0001,.25)
phi=630*Polynomial([0,1])**4*Polynomial([1,-1])**4
coeff=[8.**4,-4*8.**3,6*8.**2,-4*8.,1.]
L=[];Q=[];LPsi=[]
for start in starts:
    u=(t-start)/duration;un=(tn-start)/duration
    mask=(u>=0)&(u<=1);maskn=(un>=0)&(un<=1)
    l=np.zeros(len(t));q=np.zeros(len(tn));p=np.zeros(len(tn))
    l[mask]=phi(u[mask])/duration*g.dt
    q[maskn]=wt[maskn]*sum(coeff[k]*phi.deriv(k)(un[maskn])/duration**(k+1) for k in range(5))
    p[maskn]=wt[maskn]*phi(un[maskn])/duration
    L.append(l);Q.append(q);LPsi.append(p)
L=np.asarray(L);Q=np.asarray(Q);LPsi=np.asarray(LPsi)
assert np.max(np.abs(L.sum(axis=1)-1))<1e-6
clean=Q@nodes['h']-LPsi@nodes['ref']
rng=np.random.default_rng(1731)
sigma_h=.01  # independent additive squared-distance measurement errors [m^2]
noisy=clean+Q@rng.normal(0,sigma_h,nodes['h'].shape)
noise_cov=sigma_h**2*(Q@Q.T) # includes correlations between overlapping windows

def evalstate(k,i):
    return tuple(evaluation[x][k,i] for x in ['p','v','R','Omega','f','q'])
metrics=[];saved={}
for edge,(i,j) in enumerate(g.E):
    X=np.concatenate([log['y'][:,i*20:(i+1)*20],log['y'][:,j*20:(j+1)*20]],axis=1)
    Xtest=np.asarray([r.pair_feature(evalstate(k,i),evalstate(k,j)) for k in range(len(t))])
    scaler=StandardScaler().fit(X);X=scaler.transform(X);Xtest=scaler.transform(Xtest)
    K=np.exp(-cdist(X,X,'sqeuclidean')/(2*4.**2))
    Kobs=L@K@L.T
    Kcross=L@np.exp(-cdist(X,Xtest,'sqeuclidean')/(2*4.**2))
    truth=np.asarray([r.dmod.delta(i,j,evalstate(k,i),evalstate(k,j)) for k in range(len(t))])
    for label,values,noise in [('clean',clean,np.zeros_like(noise_cov)),('noisy_h',noisy,noise_cov)]:
        yy=values[:,edge];mean=float(yy.mean());scale=max(float(yy.std()),1.)
        cov=Kobs+noise/scale**2+1e-8*np.eye(len(starts))
        ch=cho_factor(cov,lower=True)
        alpha=cho_solve(ch,(yy-mean*L.sum(axis=1))/scale)
        mu=mean+scale*(Kcross.T@alpha)
        sd=scale*np.sqrt(np.maximum(1-np.sum(Kcross*cho_solve(ch,Kcross),axis=0),1e-12))
        error=truth-mu;ratio=np.abs(error)/(4*sd)
        metrics.append(dict(edge=[i+1,j+1],measurement=label,rmse=float(np.sqrt(np.mean(error**2))),
                            max_ratio=float(ratio.max()),coverage=float(np.mean(ratio<=1)),
                            max_error=float(np.abs(error).max()),mean_std=float(sd.mean())))
        saved[f'{label}_error_{edge}']=error;saved[f'{label}_sd_{edge}']=sd
    print('Completed edge',edge+1,flush=True)
results=dict(protocol='Offline integral-observation GP trained on the disturbed log; evaluated on separate nominal log (shared initial state retained).',
             windows=len(starts),window_length=duration,window_stride=.25,
             acquisition='Y=Q*h-Lpsi*eta4_ref; no pointwise residual or perturbation used in the acquisition/fitting.',
             kernel='Unit RBF length 4 with training-only standardization; mean/scale from acquired integral data; regularizer 1e-8.',
             sigma_h=sigma_h,noise_model='Independent Gaussian errors in squared-distance observations; exact remaining states/inputs. Full overlapping-window covariance Q Q^T is included.',
             evaluation='2001 nominal-log states per edge. Analytic residual is used only for scoring.',
             metrics=metrics,
             limitations='No new closed-loop run with these regressors, no uncertain-state-input test, no real sensor/motor validation, no uniform-domain confidence claim. Gaussian test noise is not the bounded-error RKHS hypothesis.')
(HERE/'integral_gp_results.json').write_text(json.dumps(results,indent=2)+'\n')
np.savez_compressed(HERE/'integral_gp_results.npz',t=t,**saved,clean_observations=clean,noisy_observations=noisy)
print(json.dumps(results,indent=2),flush=True)
