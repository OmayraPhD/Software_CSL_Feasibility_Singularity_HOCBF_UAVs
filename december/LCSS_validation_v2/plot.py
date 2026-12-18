from pathlib import Path
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).parent
r=json.loads((p/'offline.json').read_text()); d=[x for x in r if x['name'] in ['broad_D0.5','broad_D1','broad_D1.5','broad_D2','broad_changed','broad_nonlinear','broad_retrained_D1']]
fig,ax=plt.subplots(figsize=(8,4));ax.bar(range(len(d)),[100*x['coverage'] for x in d]);ax.set_xticks(range(len(d)),['0.5x','1x','1.5x','2x','Changed','Nonlinear','Broad-trained'],rotation=20);ax.set_ylim(0,105);ax.set_ylabel('Empirical envelope coverage (%)');ax.set_title('Independent broad-state residual evaluation');fig.tight_layout();fig.savefig(p/'gp_coverage.png',dpi=180);plt.close(fig)
for names,filename in [(['cross3_nominal','cross3_zero','hetero_GP','stagger4_GP','stagger6_GP'],'separation_success.png'),(['ring4_zero','ring4_GP','ring6_zero','ring6_GP'],'separation_symmetric.png')]:
 fig,ax=plt.subplots(figsize=(8,4));
 for n in names:
  l=np.load(p/(n+'.npz'))['log'];ax.plot(l[:,0],l[:,1],label=n)
 ax.axhline(.8,ls='--',label='d_min');ax.set_xlabel('Time (s)');ax.set_ylabel('Minimum pairwise separation (m)');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(p/filename,dpi=180);plt.close(fig)
