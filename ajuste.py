import experimento as e
import numpy as np,pandas as pd,optuna,time
from pathlib import Path

def run_tuning(out=e.BASE/'resultados'):
 out=Path(out); optuna.logging.set_verbosity(optuna.logging.WARNING); cal=[]
 for seed in [901,902,903]:
  inst=e.make('calibracion',80,residual=100,seed=seed);D=inst['d'][:,inst['slots']];cal.append((D,e.values(D,e.exact(D))[0]))
 def objective(trial):
  T0=trial.suggest_float('T0_cm',100,50000,log=True);Tend=trial.suggest_float('Tend_cm',1,100,log=True);return np.mean([100*(e.values(D,e.anneal(D,np.random.default_rng(40+i),T0,Tend))[0]/f-1) for i,(D,f) in enumerate(cal)])
 st=optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=42));st.optimize(objective,n_trials=30);st.trials_dataframe().to_csv(out/'optuna_ensayos.csv',index=False);results=[]
 for inst in e.instances():
  if inst['name'] not in ['R47-tension','S123','S1000']:continue
  D=inst['d'][:,inst['slots']];f=e.values(D,e.exact(D))[0]
  for s in range(30):
   for label,pars in [('base',(10000.,20.)),('ajustado',(st.best_params['T0_cm'],st.best_params['Tend_cm']))]:
    t=time.perf_counter();a=e.anneal(D,np.random.default_rng(s),*pars);results.append(dict(instance=inst['name'],seed=s,config=label,gap_length_pct=100*(e.values(D,a)[0]/f-1),seconds=time.perf_counter()-t))
 pd.DataFrame(results).to_csv(out/'optuna_prueba.csv',index=False);(out/'optuna_mejor.json').write_text(__import__('json').dumps(dict(params=st.best_params,cal_gap=st.best_value,version=optuna.__version__),indent=2));print(st.best_params,st.best_value);return pd.DataFrame(results)
if __name__=='__main__':run_tuning()
