"""Fixed-trajectory GP sensitivity check for the current manuscript.

Analytic simulated residuals, noiseless states, and the original posterior
standard deviation are used throughout. This is an empirical regression
comparison, not a new closed-loop or uniform-domain safety validation.
"""
from pathlib import Path
import json
import warnings
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,RBF,WhiteKernel,Matern
import safety_critical_direct_h_gp_robustness as r

warnings.filterwarnings('ignore',category=DeprecationWarning)
warnings.filterwarnings('ignore',category=RuntimeWarning)
HERE=Path(__file__).resolve().parent
g=r.g
base_path=HERE/'nominal_training_trajectory.npz'
if base_path.exists():
    base=np.load(base_path)
else:
    base=g.run_fourth_order()
    assert base['fail'] is None
    np.savez_compressed(base_path,**{k:v for k,v in base.items() if k!='fail'})
    print('Original nominal training trajectory cached.',flush=True)

test=np.load(HERE/'original_gp_trajectory.npz')
states=test['y']
Xtest=[]
for i,j in g.E:
    Xtest.append(np.asarray([r.pair_feature(g.unpack(y,i),g.unpack(y,j)) for y in states]))
target=test['delta']

# Reconstruct the original 202 labels per edge with the original seed/order.
r.RNG=np.random.default_rng(19)
datasets=[]
for i,j in g.E:
    X,Y=[],[]
    for k in range(0,len(base['t']),20):
        si=r.get_state(base,k,i);sj=r.get_state(base,k,j)
        X.append(r.pair_feature(si,sj));Y.append(r.dmod.delta(i,j,si,sj))
        sii=r.jitter_state(si);sjj=r.jitter_state(sj)
        X.append(r.pair_feature(sii,sjj));Y.append(r.dmod.delta(i,j,sii,sjj))
    datasets.append((np.asarray(X),np.asarray(Y)))

# Add intermediate nominal timestamps; retain every original training point.
augmented=[]
for rr,(i,j) in enumerate(g.E):
    X,Y=[],[]
    for k in range(10,len(base['t']),20):
        si=r.get_state(base,k,i);sj=r.get_state(base,k,j)
        X.append(r.pair_feature(si,sj));Y.append(r.dmod.delta(i,j,si,sj))
        sii=r.jitter_state(si);sjj=r.jitter_state(sj)
        X.append(r.pair_feature(sii,sjj));Y.append(r.dmod.delta(i,j,sii,sjj))
    augmented.append((np.vstack((datasets[rr][0],X)),np.r_[datasets[rr][1],Y]))

indices=np.array([2*b+j for b in range(0,101,2) for j in [0,1]])
sparse=[(X[indices],Y[indices]) for X,Y in datasets]

configs=[('RBF',4.,202,datasets),('RBF',2.,202,datasets),
         ('RBF',8.,202,datasets),('Matern52',4.,202,datasets),
         ('RBF',4.,102,sparse),('RBF',4.,402,augmented)]
for seed in [7,31]:
    r.RNG=np.random.default_rng(seed)
    seeded=[]
    for i,j in g.E:
        X,Y=[],[]
        for k in range(0,len(base['t']),20):
            si=r.get_state(base,k,i);sj=r.get_state(base,k,j)
            X.append(r.pair_feature(si,sj));Y.append(r.dmod.delta(i,j,si,sj))
            sii=r.jitter_state(si);sjj=r.jitter_state(sj)
            X.append(r.pair_feature(sii,sjj));Y.append(r.dmod.delta(i,j,sii,sjj))
        seeded.append((np.asarray(X),np.asarray(Y)))
    configs.append((f'RBF_seed{seed}',4.,202,seeded))
rows=[]
baseline_mu=None
for family,length,n,data in configs:
    mus=[];stds=[];latent=[]
    for rr,(X,Y) in enumerate(data):
        assert len(Y)==n
        scaler=StandardScaler().fit(X)
        signal=RBF(length,length_scale_bounds='fixed') if family.startswith('RBF') else Matern(length,length_scale_bounds='fixed',nu=2.5)
        kernel=ConstantKernel(1.,constant_value_bounds='fixed')*signal+WhiteKernel(1e-4,noise_level_bounds='fixed')
        gp=GaussianProcessRegressor(kernel=kernel,alpha=1e-8,normalize_y=True,optimizer=None).fit(scaler.transform(X),Y)
        mu,std=gp.predict(scaler.transform(Xtest[rr]),return_std=True)
        mus.append(mu);stds.append(std)
        latent.append(np.sqrt(np.maximum(0.,std**2-1e-4*np.asarray(gp._y_train_std)**2)))
    mu=np.asarray(mus).T;std=np.asarray(stds).T
    error=target-mu;ratios=np.abs(error)/(4*std+1e-12)
    row=dict(kernel=family,length=length,n_per_edge=n,
             rmse=float(np.sqrt(np.mean(error**2))),
             max_ratio=float(np.max(ratios)),
             coverage=float(np.mean(ratios<=1.)),
             worst_error=float(np.max(np.abs(error))),
             mean_std=float(np.mean(std)))
    if family=='RBF' and length==4 and n==202:
        assert np.max(np.abs(mu-test['mu']))<1e-6
        assert np.max(np.abs(std-test['std']))<1e-6
        baseline_mu=mu;baseline_std=std
        row['latent_std_max_ratio']=float(np.max(np.abs(error)/(4*np.asarray(latent).T+1e-12)))
    rows.append(row)
    print(json.dumps(row),flush=True)

beta_rows=[]
for beta in [1.,4.,16.,64.]:
    rat=np.abs(target-baseline_mu)/(np.sqrt(beta)*baseline_std+1e-12)
    beta_rows.append(dict(beta=beta,max_ratio=float(np.max(rat)),coverage=float(np.mean(rat<=1.))))
result=dict(protocol='Fixed disturbed evaluation trajectory from original RBF(length=4), beta=16 controller; 2001 state evaluations per edge. Fitting uses the separate nominal trajectory plus state perturbations. The shared initial state is retained. Original seed 19, nested training sizes, additional seeds 7 and 31. Preprocessing fitted on each training set. Pointwise analytic labels and original predictive standard deviations. This is not statistical independence, a new closed-loop comparison, or uniform domain certification.',
            test_samples_per_edge=len(states),model_comparison=rows,beta_comparison=beta_rows)
(HERE/'gp_sensitivity_results.json').write_text(json.dumps(result,indent=2)+'\n')
np.savez_compressed(HERE/'gp_sensitivity_datasets.npz',
                    **{f'X202_{rr}':x for rr,(x,y) in enumerate(datasets)},
                    **{f'Y202_{rr}':y for rr,(x,y) in enumerate(datasets)},
                    **{f'X402_{rr}':x for rr,(x,y) in enumerate(augmented)},
                    **{f'Y402_{rr}':y for rr,(x,y) in enumerate(augmented)})
print('Beta comparison:',json.dumps(beta_rows),flush=True)
