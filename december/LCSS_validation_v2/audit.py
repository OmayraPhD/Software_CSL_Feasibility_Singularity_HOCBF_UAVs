from validate import *
# Full-grid baseline aggregate LP and independent input-affinity check.
d=np.load(P/'cross3_zero.npz');z=d['z'];e=d['edges'];m=np.full(3,1.3);J=np.tile([.022,.022,.04],(3,1));L=law(3,scale=0);sc=np.tile(S,3);gg=[]
for zz in z:
 A=rows(zz,m,J,e)*sc;ell=barriers(zz,m,J,L,e)[:,4];f=zz[:,18];q=zz[:,19];lo=np.full((3,4),-1.);hi=-lo;lo[:,0]=np.maximum(-1,(-8*q-16*(f-1))/100);hi[:,0]=np.minimum(1,(-8*q+16*(25-f))/100);l=linprog(np.r_[np.zeros(12),-1.],A_ub=np.c_[-A,np.ones(len(A))],b_ub=ell,bounds=list(zip(lo.ravel(),hi.ravel()))+[(None,None)],method='highs');assert l.success;gg.append(l.x[-1])
np.save(P/'cross3_zero_gamma_full.npy',gg);print('full-grid gamma',min(gg), 't',np.argmin(gg)*.005,flush=True)
# Independent calibration versus held-out testing, fixed broad-trained GP.
L=law(3);g=fit(broad(3,np.random.default_rng(20261211),500),m,J,L,e);cal=broad(3,np.random.default_rng(20261212),3000);test=broad(3,np.random.default_rng(20261213),3000)
mu,s=predict(g,cal,e);delta=barriers(cal,m,J,L,e)[...,4]-barriers(cal,m,J,law(3,scale=0),e)[...,4];ratio=np.abs(delta-mu)/s;k=float(np.max(ratio));mu,s=predict(g,test,e);delta=barriers(test,m,J,L,e)[...,4]-barriers(test,m,J,law(3,scale=0),e)[...,4];err=np.abs(delta-mu);out={'calibration_states':len(cal),'test_states':len(test),'multiplier':k,'test_4sigma_violations':int((err>4*s).sum()),'test_calibrated_envelope_violations':int((err>k*s).sum()),'test_calibrated_residual_bound_violations':int((np.abs(delta)>np.abs(mu)+k*s).sum()),'mean_calibrated_half_width':float(np.mean(k*s)),'mean_4sigma':float(np.mean(4*s)),'test_rmse':float(np.sqrt(np.mean(err**2)))};print(out,flush=True);(P/'calibration.json').write_text(json.dumps(out,indent=2));(P/'baseline_gamma.json').write_text(json.dumps({'min':float(min(gg)),'t':float(np.argmin(gg)*.005),'samples':len(gg)}))
# Record all exact coefficients from generator.
(P/'disturbance_coefficients.json').write_text(json.dumps({f'{n}_seed{s}':{k:v.tolist() if hasattr(v,'tolist') else v for k,v in zip(['Dp_diag','Dv_diag','bf','Ktau_diag','btau','nonlinear'],law(n,seed=s))} for n in [3,4,6] for s in [217,218]},indent=2))
