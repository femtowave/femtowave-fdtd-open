"""Render retained NTFF benchmark measurements; no timing is inferred."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('measurements',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--holdout',type=Path)
    args=parser.parse_args()
    data=json.loads(args.measurements.read_text())
    grids=sorted(data,key=int)
    fig,axes=plt.subplots(1,3 if args.holdout else 2,figsize=(15 if args.holdout else 11,4.9))
    colors=('#697584','#168b91')
    for i,key in enumerate(grids):
        item=data[key]
        a=np.array(item['main_cpu_wall_s']);b=np.array(item['gpu_wall_s'])
        if not (a.shape==b.shape==(5,) and np.isfinite(a).all() and np.isfinite(b).all() and (a>0).all() and (b>0).all()):
            raise ValueError('Expected five positive finite timing pairs')
        for j,values in enumerate((a,b)):
            x=i+(j-.5)*.34
            axes[0].bar(x,np.median(values),width=.30,color=colors[j],alpha=.85,
                label=('Main: CPU NTFF','Candidate: GPU NTFF')[j] if i==0 else None)
            axes[0].plot(x+np.linspace(-.07,.07,5),values,'o',ms=3,color='black',alpha=.6)
        axes[0].text(i,max(a.max(),b.max())*1.06,
            f'{np.median(a)/np.median(b):.2f}x overall',ha='center',fontsize=10)
        cpu=item['candidate_cpu_ntff_s_single'];gpu=np.median(item['gpu_ntff_s'])
        axes[1].bar(i-.17,cpu,width=.30,color=colors[0],alpha=.85,
            label='Candidate CPU: one observation' if i==0 else None)
        axes[1].bar(i+.17,gpu,width=.30,color=colors[1],alpha=.85,
            label='Candidate GPU: median of five' if i==0 else None)
        axes[1].text(i-.17,cpu*1.03,f'{cpu:.3f}',ha='center',fontsize=9)
        axes[1].text(i+.17,gpu*1.03,f'{gpu:.3f}',ha='center',fontsize=9)
    for ax,title in zip(axes,('Whole-process wall time','Inclusive NTFF postprocessing')):
        ax.set_title(title);ax.set_ylabel('Seconds');ax.set_xticks(range(len(grids)),[f'{g} cubed grid' for g in grids])
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.set_ylim(0,ax.get_ylim()[1]*1.15)
        ax.legend(fontsize=8,loc='upper left')
    if args.holdout:
        h=json.loads(args.holdout.read_text())
        values=[h['main_cpu_wall_s'],h['gpu_wall_s']]
        if not h['passed'] or not np.isfinite(values).all() or min(values)<=0:
            raise ValueError('Holdout must be a passed finite observation')
        ax=axes[2]
        ax.bar([0,1],values,color=colors,width=.55,alpha=.85)
        for i,value in enumerate(values):ax.text(i,value+max(values)*.035,f'{value:.2f} s',ha='center')
        ax.set_xticks([0,1],['Main CPU','Candidate GPU'])
        ax.set_ylabel('Whole-process seconds');ax.set_ylim(0,max(values)*1.25)
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        ax.set_title('220 fs / 501 wavelengths / grid 100\nOne pair: '+f'{100*(1-values[1]/values[0]):.1f}% less wall time')
    fig.suptitle('V100 NTFF | Left/middle: 2,000 steps, 101 wavelengths | All: 181 cut angles + 32 x 64 quadrature')
    fig.text(.5,.015,'Dots: five interleaved runs. NTFF includes packing, transfers, phase generation, projection and output.',
        ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.05,1,.92))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=180)


if __name__=='__main__':
    main()
