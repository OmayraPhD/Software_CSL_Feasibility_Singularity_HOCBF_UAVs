from pathlib import Path
import importlib.util,sys,warnings,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT
spec=importlib.util.spec_from_file_location('compact_geom',SOURCE/'safety_critical_direct_h_geometry_study.py')
g=importlib.util.module_from_spec(spec);sys.modules[spec.name]=g;spec.loader.exec_module(g)
warnings.filterwarnings('ignore',category=DeprecationWarning)
warnings.filterwarnings('ignore',category=RuntimeWarning)
cache=ROOT/'comparison_runs.npz'
if not cache.exists():
    nominal=g.run_nominal();second=g.run_second_order()
    assert second['fail'] is not None
    fourth=np.load(SOURCE/'nominal_training_trajectory.npz')
    failure=second['fail']
    print('Failure metadata keys:',list(failure),flush=True)
    np.savez_compressed(cache,nom_t=nominal['t'],nom_d=np.min(nominal['dist'],axis=1),
                        second_t=np.asarray([r[0] for r in second['records']]),
                        second_d=np.asarray([np.min(r[1]) for r in second['records']]),
                        fourth_t=fourth['t'],fourth_d=np.min(fourth['dist'],axis=1),
                        failure_t=failure['time'],failure_d=np.min(failure['dist']),
                        failure_margin=failure['Gamma'],failure_rows=failure['gamma'],
                        fourth_margin=np.min(fourth['Gamma_ext']))
data=np.load(cache)
assert abs(np.min(data['nom_d'])-.3)<.0005  # Published to three decimals.
assert abs(float(data['failure_t'])-4.53)<1e-9
assert abs(float(data['failure_margin'])+2.815)<.005
assert abs(np.min(data['fourth_d'])-.822)<.001
assert abs(float(data['fourth_margin'])-5278.6)<.1

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.6,
                     'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
                     'legend.fontsize':6.7,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(3.43,1.8),layout='constrained')
ax.plot(data['nom_t'],data['nom_d'],color='#D55E00',lw=1.3,ls='--',label='Nominal')
ax.plot(data['second_t'],data['second_d'],color='#0072B2',lw=1.3,label='Thrust only')
ax.plot(data['fourth_t'],data['fourth_d'],color='#009E73',lw=1.6,label='Fourth order')
ax.axhline(g.dmin,color='.25',ls=':',lw=1)
ax.text(6.47,.83,r'$d_{\min}=0.8$ m',fontsize=6.7,ha='right',va='bottom',
        bbox=dict(facecolor='white',edgecolor='none',pad=.25,alpha=.85))
ax.scatter([float(data['failure_t'])],[float(data['failure_d'])],color='#0072B2',s=14,zorder=5)
ax.annotate('QP infeasible',xy=(float(data['failure_t']),float(data['failure_d'])),
            xytext=(3.67,1.2),fontsize=6.8,
            arrowprops=dict(arrowstyle='->',lw=.7,color='.25'),ha='left')
ax.set(xlim=(3.5,6.5),ylim=(.2,2.1),xlabel='Time [s]',ylabel='Minimum separation [m]')
ax.set_xticks([3.5,4,4.5,5,5.5,6,6.5]);ax.set_yticks([.4,.8,1.2,1.6,2.0])
ax.grid(alpha=.18,lw=.5);ax.legend(loc='lower center',ncol=3,frameon=False,
                                     bbox_to_anchor=(.5,1.015),columnspacing=.7,
                                     handlelength=1.8,handletextpad=.5,borderaxespad=0)
fig.savefig(ROOT.parent/'compact_crossing.pdf')
fig.savefig(ROOT/'compact_crossing_preview.png',dpi=220)
plt.close(fig)
summary={k:float(data[k]) for k in ['failure_t','failure_d','failure_margin','fourth_margin']}
summary.update(nominal_min=float(np.min(data['nom_d'])),fourth_min=float(np.min(data['fourth_d'])),
               failure_row_min=float(np.min(data['failure_rows'])))
(ROOT/'comparison_check.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary),flush=True)
