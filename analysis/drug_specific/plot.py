import argparse
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', type=Path, required=True)
p = parser.parse_args().out
rows=[r for r in csv.DictReader((p/'by_drug.csv').open()) if r['target']=='mean']
stats=[r for r in csv.DictReader((p/'summary.csv').open()) if r['target']=='mean']
plt.rcParams.update({'font.family':'Arial','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.linewidth':.65})
fig,axs=plt.subplots(1,2,figsize=(8.6,2.9),gridspec_kw={'width_ratios':[1.05,1]})
rng=np.random.default_rng(2026)
for i,m in enumerate(['Ridge','MLP','CWRL']):
 y=2-i
 c=['#625799','#1b76d2','#bb5629'][i]
 d=np.array([float(r[m])-float(r['Zero']) for r in rows])*1e8
 s=next(r for r in stats if r['model']==m and r['reference']=='Zero')
 lo,hi=np.array([float(s[f'paired_drug_ci_{end}_delta']) for end in ['low','high']])*1e8
 axs[0].set_xscale("symlog",linthresh=1); axs[0].set_xticks([-1000,-10,0,10,1000],["−1000","−10","0","10","1000"])
 axs[0].scatter(d,y+rng.uniform(-.24,.24,len(d)),s=10,c=c,alpha=.52,lw=0)
 axs[1].plot([lo,hi],[y,y],lw=1.6,color=c)
 axs[1].scatter([d.mean()],[y],c=c,s=38,ec='white',lw=.6,zorder=4)
for n,ax in enumerate(axs):
 ax.set_yticks([2,1,0],['Ridge','MLP','CWRL'])
 ax.set_ylim(-.55,2.55);ax.tick_params(axis='y',length=0)
 ax.axvline(0,color='black',lw=.75,ls='--',zorder=0)
 ax.set_title(['Held-out drugs (n = 94)','Drug mean and 95% paired bootstrap interval'][n],fontsize=10,pad=9)
 ax.set_xlabel(('Symlog scale, ' if n==0 else '')+'MSE difference vs. Zero (×10$^{-8}$)',labelpad=5)
fig.tight_layout(w_pad=2)
for ext in ['png','pdf']:fig.savefig(p/('paired.'+ext),dpi=200,bbox_inches='tight')
