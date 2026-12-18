"""Data-grounded companion animation; no rerun or invented trajectory frames."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter

HERE=Path(__file__).resolve().parent
DATA=HERE
nom=np.load(HERE/'nominal_video_trajectory.npz')
p4=np.load(DATA/'nominal_training_trajectory.npz')
gp=np.load(DATA/'original_gp_trajectory.npz')
old=np.load(DATA/'comparison_runs.npz')
stress=np.load(HERE/'relaxation_dt_0.0005.npz')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                     'axes.titlesize':11,'axes.labelsize':10,'legend.fontsize':8})
fig=plt.figure(figsize=(12.8,7.2),dpi=100,facecolor='white')
writer=FFMpegWriter(fps=25,codec='libx264',bitrate=2200,
                   extra_args=['-pix_fmt','yuv420p','-movflags','+faststart'])
colors=['#0072B2','#D55E00','#009E73']

def card(title,lines,frames):
    fig.clear();ax=fig.add_axes([.06,.06,.88,.88]);ax.axis('off')
    ax.text(0,.9,title,fontsize=23,weight='bold',color='#183354',va='top')
    for j,line in enumerate(lines):ax.text(.01,.70-j*.115,line,fontsize=15,va='top',linespacing=1.35)
    for _ in range(frames):writer.grab_frame()

def baseline_scene():
    fig.clear();fig.suptitle('Recorded three-UAV trials: crossing excerpt of the original 10 s experiment',fontsize=16,y=.98)
    grid=fig.add_gridspec(2,2,left=.07,right=.96,bottom=.10,top=.91,hspace=.40,wspace=.23)
    a=fig.add_subplot(grid[0,0],projection='3d');b=fig.add_subplot(grid[0,1],projection='3d')
    dist=fig.add_subplot(grid[1,0]);err=fig.add_subplot(grid[1,1])
    curves=[]
    for ax,title in [(a,'Zero uncertainty: fourth-order filter'),(b,'Disturbed dynamics: GP-robust filter')]:
        ax.set(xlim=(-2.7,2.7),ylim=(-2.7,2.7),zlim=(1.1,2.7),xlabel='x [m]',ylabel='y [m]',zlabel='z [m]',title=title)
        ax.view_init(elev=22,azim=-64);ax.set_box_aspect((1,1,.45))
        local=[]
        for c in colors:
            ln,=ax.plot([],[],[],color=c,lw=2);pt,=ax.plot([],[],[],'o',color=c,ms=7,mec='white');local.append((ln,pt))
        curves.append(local)
    for i in range(3):a.plot(nom['p'][:,i,0],nom['p'][:,i,1],nom['p'][:,i,2],color='.6',ls='--',lw=.9)
    a.text2D(.02,.94,'Dashed grey: direct-thrust nominal',transform=a.transAxes,fontsize=8)
    dist.set(xlim=(3.3,6.8),ylim=(.2,2.1),xlabel='Time [s]',ylabel='Minimum separation [m]',title='Distance comparison (crossing zoom)')
    dl=[]
    for label,c,style in [('Direct-thrust nominal','#777777','--'),('Fourth order','#0072B2','-'),('GP robust','#009E73','-')]:
        line,=dist.plot([],[],color=c,ls=style,lw=2,label=label);dl.append(line)
    dist.axhline(.8,color='black',ls=':',lw=1,label='Required 0.8 m')
    dist.scatter([4.53],[1.672596],marker='x',color='#D55E00',s=45,label='Thrust-only QP fails')
    cursor=dist.axvline(3,color='.5',lw=.7)
    dist.legend(loc='upper right',ncol=2,fontsize=7.8);dist.grid(alpha=.2)
    err.set(xlim=(0,10),ylim=(0,1.08),xlabel='Time [s]',ylabel=r'$|\delta-\mu|/(4\sigma)$',title='Original GP fit: empirical residual-error envelope')
    er,=err.plot([],[],color='#7B3294',lw=1.8);err.axhline(1,color='black',ls=':',label='Envelope threshold')
    err.legend(loc='upper right');err.grid(alpha=.2)
    label=fig.text(.5,.025,'',ha='center',fontsize=11,color='#183354')
    for k in list(range(600,1401,4))+[2000]*50:
        t=float(p4['t'][k])
        for case,data in enumerate([p4,gp]):
            for i,(ln,pt) in enumerate(curves[case]):
                xyz=data['p'][:k+1,i];ln.set_data_3d(xyz[:,0],xyz[:,1],xyz[:,2]);pt.set_data_3d([xyz[-1,0]],[xyz[-1,1]],[xyz[-1,2]])
        for line,data in zip(dl,[nom,p4,gp]):line.set_data(data['t'][:k+1],data['dist'][:k+1].min(axis=1))
        cursor.set_xdata([t,t]);er.set_data(gp['t'][:k+1],gp['coverage_ratio'][:k+1].max(axis=1))
        label.set_text(f't = {t:5.2f} s   |   Original minimum distances: nominal 0.300 m; fourth order 0.822 m; GP robust 0.895 m')
        writer.grab_frame()

def stress_scene():
    fig.clear();fig.suptitle('Additional two-UAV stress test: positive minimum slack, torque bound 0.1 N m',fontsize=16,y=.98)
    grid=fig.add_gridspec(2,2,left=.08,right=.96,bottom=.10,top=.90,hspace=.43,wspace=.25)
    pos=fig.add_subplot(grid[0,0]);margin=fig.add_subplot(grid[0,1]);dist=fig.add_subplot(grid[1,0]);control=fig.add_subplot(grid[1,1])
    ys=stress['y'].reshape(-1,2,20);rec=stress['records'];ts=rec[:,0]
    pos.set(xlim=(-.65,.65),ylim=(1.47,1.57),xlabel='x [m]',ylabel='z [m]',title='Additional trajectory (x-z projection)')
    path=[]
    for i,c in enumerate(colors[:2]):
        ln,=pos.plot([],[],color=c,lw=2);pt,=pos.plot([],[],'o',color=c,ms=9,label=f'UAV {i+1}');path.append((ln,pt))
    pos.legend();pos.grid(alpha=.2)
    margin.set(xlim=(0,.12),ylim=(-135,150),xlabel='Time [s]',ylabel='HOCBF margin / deficit',title='Initial phase: hard QP is infeasible')
    gl,=margin.plot([],[],color='#0072B2',lw=2,label=r'$\Gamma_{ext}$');sl,=margin.plot([],[],color='#D55E00',lw=2,label=r'$s_\star$')
    margin.axhline(0,color='black',ls=':',lw=1);margin.legend();margin.grid(alpha=.2)
    dist.set(xlim=(0,1),ylim=(.75,1.02),xlabel='Time [s]',ylabel='Separation [m]',title='Measured separation and relaxed lower bound')
    dd,=dist.plot([],[],color='#0072B2',lw=2,label='Observed distance');bd,=dist.plot([],[],color='#009E73',ls='--',lw=2,label='Slack-based bound')
    dist.axhline(.8,color='black',ls=':',label='Original 0.8 m requirement');dist.legend();dist.grid(alpha=.2)
    control.set(xlim=(0,.12),ylim=(-110,110),xlabel='Time [s]',ylabel=r'Thrust acceleration [N/s$^2$]',title='Steep initial intervention (time zoom)')
    ul=[]
    for i,c in enumerate(colors[:2]):
        l,=control.plot([],[],color=c,lw=1.8,ls='-' if i==0 else '--',label=f'UAV {i+1}');ul.append(l)
    control.axhline(100,color='.4',ls=':',lw=.8);control.axhline(-100,color='.4',ls=':',lw=.8);control.legend();control.grid(alpha=.2)
    label=fig.text(.5,.025,'',ha='center',fontsize=10,color='#183354')
    for k in list(range(0,len(ts),10))+[len(ts)-1]*50:
        for i,(ln,pt) in enumerate(path):
            ln.set_data(ys[:k+1,i,0],ys[:k+1,i,2]);pt.set_data([ys[k,i,0]],[ys[k,i,2]])
        gl.set_data(ts[:k+1],rec[:k+1,1]);sl.set_data(ts[:k+1],rec[:k+1,2])
        dd.set_data(ts[:k+1],np.sqrt(rec[:k+1,4]+.8**2));bd.set_data(ts[:k+1],np.sqrt(np.maximum(0,stress['lower_bound'][:k+1])))
        for i,l in enumerate(ul):l.set_data(ts[:k+1],stress['w'][:k+1,4*i])
        label.set_text(f't = {ts[k]:.3f} s   |   Max slack 122.639; min distance 0.862 m; slack-based lower bound 0.781 m   |   Sampled numerical test')
        writer.grab_frame()

out=HERE.parent/'LCSS_26-1534_review_video.mp4'
with writer.saving(fig,str(out),100):
    card('Feasibility and singularity in quadrotor safety control',[
        'Original recorded three-UAV trials + targeted checks added for the revision',
        'Omayra Yago Nieto and Leonardo Colombo',
        'Numerical simulations: exact wrench realization; no motor or hardware test',
        'The original trial is unchanged. Additional cases are labelled separately.'
    ],75)
    baseline_scene();print('Original-trial segment rendered.',flush=True)
    stress_scene();print('Positive-slack segment rendered.',flush=True)
    card('What the additional checks establish',[
        'Joint conflict: all three edges individually feasible, but aggregate margin = -136.055',
        'Minimum common relaxation selects an input while keeping actuator limits hard.',
        'Integral GP: trained without pointwise residual labels; clean/noisy barrier checks.',
        'Empirical results do not certify uniform GP confidence or intersample safety.',
        'Safety and regularity retain the explicit assumptions stated in the paper.'
    ],150)
plt.close(fig)
print('Saved',out,flush=True)
