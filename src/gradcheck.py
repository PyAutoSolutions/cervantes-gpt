import numpy as np
from gpt import *
V,C,L,T,H=11,16,2,7,4
p=init_params(V,C,L,T,seed=1,dtype=np.float64)
# romper simetría de LN para que el check sea exigente
r=np.random.default_rng(3)
for k in p:
    if '_g' in k or '_b' in k: p[k]=p[k]+r.normal(0,0.3,p[k].shape)
    else: p[k]=p[k]*10
idx=r.integers(0,V,(3,T)); tg=r.integers(0,V,(3,T))
loss,cache=forward(p,idx,H,L,tg); g=backward(p,cache,tg,H,L)
worst=0
for k in p:
    for _ in range(6):
        i=tuple(r.integers(0,s) for s in p[k].shape)
        if k=='wte': i=(idx[r.integers(0,3),r.integers(0,T)],)+i[1:]
        o=p[k][i]; e=1e-6
        p[k][i]=o+e; lp,_=forward(p,idx,H,L,tg)
        p[k][i]=o-e; lm,_=forward(p,idx,H,L,tg); p[k][i]=o
        num=(lp-lm)/(2*e); an=g[k][i]
        rel=abs(num-an)/max(1e-9,abs(num)+abs(an)); worst=max(worst,rel)
    print(f'{k:10s} ok  último rel.err={rel:.2e}')
print('PEOR ERROR RELATIVO:',worst)
