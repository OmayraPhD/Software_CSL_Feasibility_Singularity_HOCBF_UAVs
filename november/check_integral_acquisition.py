"""Temporary acquisition check; original GP training/controller remain unchanged.

Analytic disturbances are used only to check the acquired integral labels.
This is not a hardware/noise or uniform-confidence validation.
"""
from pathlib import Path
import json
import warnings
import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import leggauss
import safety_critical_direct_h_gp_robustness as r

warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=RuntimeWarning)
HERE = Path(__file__).resolve().parent
g = r.g

logpath = HERE / 'original_gp_trajectory.npz'
if not logpath.exists():
    models = r.train_gps()
    ys, ws = [], []
    original_solve = r.solve
    def logged_solve(t, y, models, uprev=None):
        ans = original_solve(t, y, models, uprev)
        if ans[0] is not None:
            ys.append(y.copy())
            ws.append(ans[0].copy())
        return ans
    r.solve = logged_solve
    out = r.run(models)
    r.summarize(out)
    if out['fail'] is not None:
        raise RuntimeError('Original GP run failed')
    np.savez_compressed(logpath, y=np.asarray(ys), w=np.asarray(ws),
                        **{k:v for k,v in out.items() if k != 'fail'})
    print('Original trajectory saved.', flush=True)

log = np.load(logpath)
Y, W, ts = log['y'], log['w'], log['t']
assert len(ts) == 2001

def rk4_fraction(y, w, step):
    k1 = r.deriv_true(y,w)
    k2 = r.deriv_true(y+.5*step*k1,w)
    k3 = r.deriv_true(y+.5*step*k2,w)
    k4 = r.deriv_true(y+step*k3,w)
    out = y + step*(k1+2*k2+2*k3+k4)/6
    for i in range(g.N):
        offset = i*g.D
        out[offset+6:offset+15] = g.project_to_so3(
            out[offset+6:offset+15].reshape(3,3)).reshape(-1)
    return out

nodepath = HERE / 'acquisition_nodes.npz'
if not nodepath.exists():
    gn, gw = leggauss(3)
    times, weights, hs, gs, truth = [], [], [], [], []
    for k in range(len(ts)-1):
        step = ts[k+1]-ts[k]
        for node, weight in zip(gn,gw):
            frac = .5*(node+1.)
            y = rk4_fraction(Y[k], W[k], frac*step)
            states = [g.unpack(y,i) for i in range(g.N)]
            hrow, grow, drow = [], [], []
            for i,j in g.E:
                z = g.fourth_order_terms(states[i],states[j])
                wpair = np.r_[W[k,4*i],W[k,4*j],
                              W[k,4*i+1:4*i+4],W[k,4*j+1:4*j+4]]
                hrow.append(z['h'])
                grow.append(z['ell']+z['A']@wpair)
                drow.append(r.dmod.delta(i,j,states[i],states[j]))
            times.append(ts[k]+frac*step)
            weights.append(.5*step*weight)
            hs.append(hrow);gs.append(grow);truth.append(drow)
    np.savez_compressed(nodepath,t=times,weights=weights,h=hs,ref=gs,truth=truth)
    print('Quadrature nodes saved.',flush=True)

nodes=np.load(nodepath)
phi=630*Polynomial([0,1])**4*Polynomial([1,-1])**4
assert abs(phi.integ()(1)-phi.integ()(0)-1) < 1e-10
assert all(abs(phi.deriv(k)(end)) < 1e-9
           for k in range(4) for end in [0.,1.])
coeff=[8.**4,-4*8.**3,6*8.**2,-4*8.,1.]
results=[]
for duration in [.5,1.,2.]:
    acquired, expected=[] , []
    for start in np.arange(0.,10.-duration+1e-10,duration):
        mask=(nodes['t']>start)&(nodes['t']<start+duration)
        u=(nodes['t'][mask]-start)/duration
        psi=phi(u)/duration
        p_adj=sum(coeff[k]*phi.deriv(k)(u)/duration**(k+1)
                  for k in range(5))
        weights=nodes['weights'][mask,None]
        lhs=np.sum(weights*(p_adj[:,None]*nodes['h'][mask]
                            -psi[:,None]*nodes['ref'][mask]),axis=0)
        rhs=np.sum(weights*psi[:,None]*nodes['truth'][mask],axis=0)
        acquired.append(lhs);expected.append(rhs)
    acquired=np.asarray(acquired);expected=np.asarray(expected)
    err=acquired-expected
    results.append(dict(window_seconds=duration,n_windows=len(acquired),
                        max_abs_error=float(np.max(np.abs(err))),
                        rms_error=float(np.sqrt(np.mean(err**2))),
                        truth_rms=float(np.sqrt(np.mean(expected**2))),
                        normalized_rms=float(np.linalg.norm(err)/np.linalg.norm(expected))))

summary=dict(note='Noiseless trajectory-label acquisition check only; no integral-observation GP fitted.',
             reproduced=dict(min_distance=float(np.min(log['dist'])),
                             max_gp_ratio=float(np.max(log['coverage_ratio'])),
                             min_margin=float(np.min(log['Gamma']))),
             integral_checks=results)
(HERE/'check_results.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2),flush=True)
