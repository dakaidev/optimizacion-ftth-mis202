from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd(); R=BASE/'resultados'; O=BASE/'figuras';O.mkdir(exist_ok=True)
S=pd.read_csv(R/'resumen.csv'); I=pd.read_csv(R/'instancias.csv'); F=pd.read_csv(R/'pareto_todos.csv'); C=pd.read_csv(R/'cobertura.csv'); B=pd.read_csv(R/'presupuesto.csv'); names=I.instance.tolist(); labels=['47 nominal','47 tensión','123','240','500','1000']; methods=['Exacto','Cercania','Recocido','Genetico','NSGA-II']; styles=['o','s','^','D','v']; colors=['#222222','#a86b26','#346eab','#43946b','#835d9d'];
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
def save(fig,n):fig.tight_layout();fig.savefig(O/(n+'.png'),dpi=240,bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(6.1,3.1)); x=np.arange(6)
for m,c,st in zip(methods,colors,styles):
 q=S[S.method==m].set_index('instance').loc[names];ax.plot(x,q.mean_gap,marker=st,color=c,label=m,linewidth=1.5)
ax.set_xticks(x,labels);ax.set_ylabel('Brecha media de cable (%)');ax.set_xlabel('Instancia');ax.legend(ncol=3,fontsize=8,loc='upper left');ax.grid(axis='y',alpha=.2);save(fig,'brecha')
fig,ax=plt.subplots(figsize=(6.1,3.1))
for m,c,st in zip(methods,colors,styles):
 q=S[S.method==m].set_index('instance').loc[names];ax.plot(x,q.mean_time,marker=st,color=c,label=m)
ax.set_yscale('log');ax.set_xticks(x,labels);ax.set_ylabel('Tiempo medio (s), escala log');ax.set_xlabel('Instancia');ax.legend(ncol=3,fontsize=8);ax.grid(axis='y',alpha=.2);save(fig,'tiempos')
fig,ax=plt.subplots(figsize=(6.1,3.2));
for name,st,c in [('S123','s',colors[2]),('S240','^',colors[3]),('S500','D',colors[1]),('S1000','o',colors[4])]:
 q=F[F.instance==name].sort_values('cost');ax.plot(q.cost-q.cost.min(),q.max_m,marker=st,color=c,label=name)
ax.set_xlabel('Costo adicional sobre el mínimo (S/)');ax.set_ylabel('Distancia máxima (m)');ax.legend();ax.grid(alpha=.2);save(fig,'pareto')
fig,ax=plt.subplots(figsize=(6.1,3));
for name,c,st in zip(names,['#222222']+colors, ['x']+styles):
 q=C[C.instance==name];n=int(I.loc[I.instance==name,'n'].iloc[0]);ax.plot(q.radius_m,100*q.served/n,marker=st,color=c,label=name)
ax.set_xlabel('Radio geométrico (m)');ax.set_ylabel('Cobertura máxima (%)');ax.legend(ncol=3,fontsize=8);ax.grid(alpha=.2);save(fig,'cobertura')
fig,ax=plt.subplots(figsize=(6.1,3.1));q=B[B.instance=='S1000'].groupby(['budget','method']).gap_length_pct.mean().reset_index()
for m,c,st in zip(methods[2:],colors[2:],styles[2:]):
 z=q[q.method==m];ax.plot(z.budget,z.gap_length_pct,marker=st,label=m,color=c)
ax.set_xscale('log');ax.set_xticks([320,1600,6400],['320','1600','6400']);ax.set_xlabel('Evaluaciones candidatas');ax.set_ylabel('Brecha media (%)');ax.legend();ax.grid(alpha=.2);save(fig,'presupuesto')
print('Figuras:',len(list(O.glob('*.png'))))
