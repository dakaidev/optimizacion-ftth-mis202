import json,time,platform
from pathlib import Path
import numpy as np,pandas as pd,scipy
from scipy.optimize import linear_sum_assignment,linprog
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
BASE=Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
DATA=json.loads((BASE/'datos_privados.json').read_text())
P,G=16,19; BUDGET=P*(G+1)
def make(name,n,copies=1,residual=None,seed=2026,real=False):
 r=np.random.default_rng(seed); b=np.array(DATA['nap_xy']); u=np.array(DATA['clients_xy']); cap=np.tile(DATA['nominal'],copies); boxes=[]; clients=[]
 for k in range(copies):
  off=np.array([1500*(k%3),1500*(k//3)]); boxes.extend(b+off); q=n//copies+(k<n%copies); clients.extend(u if real else u[r.integers(len(u),size=q)]+r.normal(0,15,(q,2))+off)
 if residual is not None: cap=np.bincount(r.choice(np.repeat(np.arange(len(cap)),cap),residual,replace=False),minlength=len(cap))
 d=np.rint(cdist(clients,boxes)*100).astype(np.int64); slots=np.repeat(np.arange(len(cap)),cap)
 return dict(name=name,n=n,m=len(cap),cap=cap,d=d,slots=slots)
def instances(): return [make('R47',47,real=True),make('R47-tension',47,residual=60,real=True),make('S123',123,residual=173),make('S240',240),make('S500',500,3,560),make('S1000',1000,6,1120)]
def values(D,a):
 z=D[np.arange(len(D)),a[:len(D)]]; return int(z.sum()),int(z.max())
def exact(D,limit=None):
 M=D if limit is None else np.where(D<=limit,D,np.inf)
 try: i,j=linear_sum_assignment(M)
 except ValueError: return None
 return np.r_[j,np.setdiff1d(np.arange(D.shape[1]),j,assume_unique=True)]
def greedy(D,order):
 n,s=D.shape; a=np.empty(s,int); free=np.ones(s,bool)
 for i in order:
  j=np.argmin(np.where(free,D[i],np.iinfo(np.int64).max)); a[i]=j; free[j]=False
 a[n:]=np.flatnonzero(free);return a
def anneal(D,r,T0=10000.,Tend=20.):
 n,s=D.shape; a=greedy(D,r.permutation(n)); cur=best=values(D,a)[0]; ba=a.copy(); T=float(T0); rate=(Tend/T)**(1/(BUDGET-1)); near=np.argsort(D,axis=1)[:,:min(16,s)]; inv=np.argsort(a)
 for _ in range(BUDGET-1):
  i=int(r.integers(n)); j=int(inv[near[i,r.integers(near.shape[1])]]) if r.random()<.7 else int(r.integers(s)); delta=int(D[i,a[j]]-D[i,a[i]])+(int(D[j,a[i]]-D[j,a[j]]) if j<n else 0)
  if delta<=0 or r.random()<np.exp(-delta/T):
   ai,aj=a[i],a[j];a[i],a[j]=aj,ai;inv[ai],inv[aj]=j,i;cur+=delta
   if cur<best: best=cur;ba=a.copy()
  T*=rate
 return ba
def child(a,b,n,r):
 s=len(a);lo,hi=sorted(r.integers(0,s+1,2));z=np.empty(s,int);z[lo:hi]=a[lo:hi];used=np.zeros(s,bool);used[z[lo:hi]]=True;remain=b[~used[b]];z[:lo]=remain[:lo];z[hi:]=remain[lo:]
 if r.random()<.8: i,j=int(r.integers(n)),int(r.integers(s));z[i],z[j]=z[j],z[i]
 return z
def popvals(D,A):
 v=D[np.arange(len(D))[None,:],A[:,:len(D)]];return np.c_[v.sum(1),v.max(1)]
def ranks(F):
 N=len(F); dom=(F[:,None]<=F[None,:]).all(2)&(F[:,None]<F[None,:]).any(2);counts=dom.sum(0);rank=np.full(N,-1);crowd=np.zeros(N);k=0
 while (rank<0).any():
  ids=np.flatnonzero((rank<0)&(counts==0));rank[ids]=k;counts-=dom[ids].sum(0)
  for c in range(2):
   z=ids[np.argsort(F[ids,c],kind='stable')];crowd[z[[0,-1]]]=np.inf;span=F[z[-1],c]-F[z[0],c]
   if len(z)>2 and span: crowd[z[1:-1]]+=(F[z[2:],c]-F[z[:-2],c])/span
  k+=1
 return rank,crowd
def order(F,multi):
 if multi:
  rank,crowd=ranks(F);return np.lexsort((-crowd,rank))
 return np.argsort(F[:,0],kind='stable')
def evolve(D,r,multi=False):
 n=len(D);A=np.array([greedy(D,r.permutation(n)) for _ in range(P)]);F=popvals(D,A)
 for _ in range(G):
  pr=np.argsort(order(F,multi));c=r.integers(P,size=(P,2,2));parents=np.take_along_axis(c,pr[c].argmin(2)[...,None],axis=2).squeeze(2);B=np.array([child(A[i],A[j],n,r) for i,j in parents]);A=np.concatenate([A,B]);F=np.concatenate([F,popvals(D,B)]);keep=order(F,multi)[:P];A,F=A[keep],F[keep]
 return A[F[:,0].argmin()],np.unique(F[ranks(F)[0]==0],axis=0) if multi else None
def frontier(D):
 pts=[];a=exact(D)
 while a is not None:
  f=values(D,a);pts.append(f);a=exact(D,f[1]-1)
 F=np.unique(pts,axis=0);return F[ranks(F)[0]==0]
def hv(F,ref):
 F=np.asarray(F)/ref;y=1.;h=0.
 for x,z in F[np.argsort(F[:,0])]:
  if x<1 and z<y: h+=(1-x)*(y-z);y=z
 return h
def coverage(inst,limit):
 n=inst['n'];D=inst['d'][:,inst['slots']];pen=(n+1)*(D.max()+1);M=np.c_[np.where(D<=limit*100,D,2*pen),np.full((n,n),pen)];i,j=linear_sum_assignment(M);return int((j<D.shape[1]).sum())
def lp(inst):
 n,m=inst['n'],inst['m'];ix=np.arange(n*m);E=csr_matrix((np.ones(n*m),(np.repeat(np.arange(n),m),ix)),shape=(n,n*m));U=csr_matrix((np.ones(n*m),(np.tile(np.arange(m),n),ix)),shape=(m,n*m));t=time.perf_counter();sol=linprog(inst['d'].ravel(),A_eq=E,b_eq=np.ones(n),A_ub=U,b_ub=inst['cap'],bounds=(0,1),method='highs');assert sol.success;return sol.fun/100,bool(np.allclose(sol.x,np.rint(sol.x))),time.perf_counter()-t
def run(out=BASE/'resultados'):
 out=Path(out);out.mkdir(exist_ok=True,parents=True);records=[];meta=[];fronts=[];cover=[];checks=[];assign=[]
 for inst in instances():
  name,n,m=inst['name'],inst['n'],inst['m'];D=inst['d'][:,inst['slots']];opt=exact(D);fopt=values(D,opt); F=frontier(D) if n<=240 else None;ref=np.array([n*D.max()+1,D.max()+1]);hopt=hv(F,ref) if F is not None else np.nan
  meta.append(dict(instance=name,n=n,m=m,slots=len(inst['slots']),variables=n*m,opt_m=fopt[0]/100,opt_max_m=fopt[1]/100,front_points=len(F) if F is not None else None,ref_sum_cm=int(ref[0]),ref_max_cm=int(ref[1]),hv_exact=hopt))
  if F is not None:
   for f in F: fronts.append(dict(instance=name,length_m=f[0]/100,max_m=f[1]/100,cost=66*n+.165*f[0]/100))
   l,integ,dt=lp(inst);assert abs(l-fopt[0]/100)<1e-5;checks.append(dict(instance=name,length_m=l,integral=integ,seconds=dt))
  for i,j in enumerate(inst['slots'][opt[:n]]):assign.append(dict(instance=name,client=i+1,nap=int(j+1),length_m=inst['d'][i,j]/100))
  for limit in [100,145,200,300]:cover.append(dict(instance=name,radius_m=limit,served=coverage(inst,limit)))
  for s in range(30):
   for method in ['Exacto','Cercania','Recocido','Genetico','NSGA-II']:
    r=np.random.default_rng(s);t=time.perf_counter();pareto=None
    if method=='Exacto':a=exact(D)
    elif method=='Cercania':a=greedy(D,r.permutation(n))
    elif method=='Recocido':a=anneal(D,r)
    else:a,pareto=evolve(D,r,method=='NSGA-II')
    dt=time.perf_counter()-t;assert np.array_equal(np.sort(a),np.arange(D.shape[1]));assert np.all(np.bincount(inst['slots'][a[:n]],minlength=m)<=inst['cap']);f=values(D,a);assert f[0]>=fopt[0];H=hv(pareto if pareto is not None else np.array([f]),ref)
    records.append(dict(instance=name,seed=s,method=method,length_m=f[0]/100,cost=66*n+.165*f[0]/100,max_m=f[1]/100,gap_length_pct=100*(f[0]/fopt[0]-1),gap_cost_pct=100*.165*(f[0]-fopt[0])/100/(66*n+.165*fopt[0]/100),seconds=dt,hv=H,hv_ratio=H/hopt if F is not None else np.nan,front_points=len(pareto) if pareto is not None else 1))
  print(name,'opt',fopt,'front',len(F) if F is not None else '-',flush=True)
  for key,val in [('corridas',records),('instancias',meta),('pareto_exacto',fronts),('cobertura',cover),('verificacion_lp',checks),('asignaciones_privadas',assign)]:pd.DataFrame(val).to_csv(out/(key+'.csv'),index=False)
 robust=[]
 for s in range(100,120):
  inst=make('robustez',123,residual=173,seed=s);D=inst['d'][:,inst['slots']];L=values(D,exact(D))[0]/100;g=values(D,greedy(D,np.random.default_rng(s).permutation(123)))[0]/100;robust.append(dict(seed=s,opt_m=L,greedy_m=g,saving_m=g-L,served_145=coverage(inst,145)))
 pd.DataFrame(robust).to_csv(out/'robustez.csv',index=False)
 df=pd.DataFrame(records);df.groupby(['instance','method'],sort=False).agg(best_cost=('cost','min'),mean_cost=('cost','mean'),sd_cost=('cost','std'),mean_length=('length_m','mean'),mean_gap=('gap_length_pct','mean'),mean_gap_cost=('gap_cost_pct','mean'),mean_time=('seconds','mean'),mean_hv=('hv','mean'),mean_hv_ratio=('hv_ratio','mean'),mean_max=('max_m','mean'),opt_runs=('gap_length_pct',lambda x:int((x<1e-9).sum()))).reset_index().to_csv(out/'resumen.csv',index=False)
 (out/'entorno.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,machine=platform.machine(),processor=platform.processor()),indent=2));return df
if __name__=='__main__':run()
