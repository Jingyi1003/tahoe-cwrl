import json,csv
import argparse
from pathlib import Path
import numpy as np
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', type=Path, required=True)
p = parser.parse_args().out
models=['Zero','Ridge','MLP','CWRL']
targets=['mean','plate6','plate14']
allrows=[]
for pat in ['zero?.csv','Ridge?.csv','MLP?_??.csv','CWRL?_??.csv']:
 for path in sorted(p.glob(pat)):
  allrows.extend(csv.DictReader(path.open()))
def write(name,rows):
 with (p/name).open('w') as f:
  w=csv.writer(f, lineterminator="\n");w.writerows(rows)
drugs=sorted(set(r['drug'] for r in allrows))
assert len(drugs)==94
s=np.zeros((94,4,3))
out=[['drug','fold','lines','target']+models+['Ridge_minus_Zero','MLP_minus_Zero','CWRL_minus_Zero','CWRL_minus_MLP']]
fold=[]
for i,d in enumerate(drugs):
 rr=[r for r in allrows if r['drug']==d]
 assert len({(r['fold'],r['lines']) for r in rr})==1
 fold.append(int(rr[0]['fold']))
 for j,m in enumerate(models):
  rows=[r for r in rr if r['model']==m]
  assert sorted(int(r['seed']) for r in rows)==([0] if j<2 else [42,43,44]),(m,d)
  s[i,j]=np.mean([[float(r[t]) for t in targets] for r in rows],0)
 for t,name in enumerate(targets):
  a=s[i,:,t]
  out.append([d,fold[-1],rr[0]['lines'],name,*a,*(a[1:]-a[0]),a[3]-a[2]])
assert sum(int(row[2]) for row in out[1::3])==4514
write('by_drug.csv',out)
write('by_seed.csv',[list(allrows[0])]+[list(r.values()) for r in allrows])
fold=np.array(fold)
ix=np.random.default_rng(2026).integers(94,size=(20000,94))
summary=[['target','model','reference','mse','delta_mse','reduction_pct','wins','paired_drug_ci_low_delta','paired_drug_ci_high_delta','folds_won']]
for t,name in enumerate(targets):
 print(name)
 for j,b in [(0,0),(1,0),(2,0),(3,0),(3,2),(3,1)]:
  v=s[:,j,t];ref=s[:,b,t];diff=v-ref
  lo,hi=np.quantile(diff[ix].mean(1),[.025,.975])
  row=[name,models[j],models[b],v.mean(),diff.mean(),-100*diff.mean()/ref.mean(),int((diff<0).sum()),lo,hi,int(sum(diff[fold==k].mean()<0 for k in range(1,6)))]
  summary.append(row)
  print('%s vs %s %.7f delta %.3g gain %.5f%% wins %d CI [%.3g,%.3g] folds %d'% (row[1],row[2],row[3]*1e4,*row[4:]))
write('summary.csv',summary)
write('by_fold.csv',[['fold','target','n_drugs',*models]]+[[k,name,(fold==k).sum(),*s[fold==k,:,t].mean(0)] for k in range(1,6) for t,name in enumerate(targets)])
