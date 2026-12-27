"""Sensitivity experiments; no change to the primary 900 runs."""
import experimento as e
import numpy as np,pandas as pd,time
from pathlib import Path

def run_extra(out=e.BASE/'resultados'):
 out=Path(out); out.mkdir(exist_ok=True,parents=True); insts=e.instances(); rows=[]; ex=[]; budget=[]
 for inst in insts:
  D=inst['d'][:,inst['slots']]; name=inst['name']; t=time.perf_counter(); F=e.frontier(D); ref=np.array([len(D)*D.max()+1,D.max()+1]); h=e.hv(F,ref)
  ex.append(dict(instance=name,n_points=len(F),hv_exact=h,time_front=time.perf_counter()-t))
  for l,m in F:rows.append(dict(instance=name,length_m=l/100,max_m=m/100,cost=66*len(D)+.165*l/100))
  print('front',name,len(F),flush=True)
 pd.DataFrame(rows).to_csv(out/'pareto_todos.csv',index=False);pd.DataFrame(ex).to_csv(out/'frentes_resumen.csv',index=False)
 # Larger budgets on the two preselected instances, 10 new seeds (30..39).
 orig=(e.P,e.G,e.BUDGET)
 for inst in [insts[2],insts[-1]]:
  D=inst['d'][:,inst['slots']]; f=e.values(D,e.exact(D))[0]; ref=np.array([len(D)*D.max()+1,D.max()+1]); F=e.frontier(D); he=e.hv(F,ref)
  for b in [320,1600,6400]:
   e.P=16;e.G=b//16-1;e.BUDGET=b
   for s in range(30,40):
    for method in ['Recocido','Genetico','NSGA-II']:
     r=np.random.default_rng(s);t=time.perf_counter();pf=None
     if method=='Recocido':a=e.anneal(D,r)
     else:a,pf=e.evolve(D,r,method=='NSGA-II')
     dt=time.perf_counter()-t; assert np.array_equal(np.sort(a),np.arange(D.shape[1]));z=e.values(D,a);budget.append(dict(instance=inst['name'],budget=b,seed=s,method=method,gap_length_pct=100*(z[0]/f-1),seconds=dt,hv_ratio=e.hv(pf if pf is not None else np.array([z]),ref)/he))
   print('budget',inst['name'],b,flush=True);pd.DataFrame(budget).to_csv(out/'presupuesto.csv',index=False)
 e.P,e.G,e.BUDGET=orig
 return pd.DataFrame(budget)
if __name__=='__main__':run_extra()
