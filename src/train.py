import numpy as np, json, time, math
from gpt import *
V,C,L,H,T,B=75,128,4,4,64,32
STEPS=2600; LR=3e-3; WARM=100
vocab=json.load(open('vocab.json')); stoi={c:i for i,c in enumerate(vocab)}
tr=np.load('train.npy').astype(np.int64); va=np.load('val.npy').astype(np.int64)
p=init_params(V,C,L,T); m={k:np.zeros_like(v) for k,v in p.items()}; s={k:np.zeros_like(v) for k,v in p.items()}
rng=np.random.default_rng(42)
def batch(d,r=rng):
    ix=r.integers(0,len(d)-T-1,B); return np.stack([d[i:i+T] for i in ix]),np.stack([d[i+1:i+T+1] for i in ix])
vr=np.random.default_rng(7); VAL=[batch(va,vr) for _ in range(8)]
def val_loss(): return float(np.mean([forward(p,x,H,L,y)[0] for x,y in VAL]))
def sample(prompt,n=220,temp=0.8,seed=1):
    r=np.random.default_rng(seed); ids=[stoi[c] for c in prompt]
    for _ in range(n):
        lg,_=forward(p,np.array([ids[-T:]]),H,L); z=lg[0,-1]/temp; pr=np.exp(z-z.max()); pr/=pr.sum()
        ids.append(int(r.choice(V,p=pr)))
    return ''.join(vocab[i] for i in ids)
CK=[0,40,120,300,700,1500,STEPS]
log={'config':dict(V=V,C=C,L=L,H=H,T=T,B=B,steps=STEPS),'train':[],'val':[],'samples':[]}
PROMPT='En un lugar de la Mancha'
t0=time.time(); ema=None
for step in range(STEPS+1):
    if step in CK:
        vl=val_loss(); log['val'].append([step,vl])
        log['samples'].append({'step':step,'val':vl,'text':sample(PROMPT),'t':time.time()-t0})
        np.savez(f'ck_{step}.npz',**p)
        print(f'CHECKPOINT {step} val={vl:.3f}\n{log["samples"][-1]["text"]}\n',flush=True)
        json.dump(log,open('log.json','w'),ensure_ascii=False)
    if step==STEPS: break
    lr=LR*min(1,(step+1)/WARM)*(0.1+0.9*0.5*(1+math.cos(math.pi*step/STEPS)))
    x,y=batch(tr); loss,c=forward(p,x,H,L,y); g=backward(p,c,y,H,L)
    norm=math.sqrt(sum(float((v*v).sum()) for v in g.values())); sc=min(1,1/(norm+1e-6))
    for k in p:
        gk=g[k]*sc; m[k]=0.9*m[k]+0.1*gk; s[k]=0.99*s[k]+0.01*gk*gk
        mh=m[k]/(1-0.9**(step+1)); sh=s[k]/(1-0.99**(step+1))
        if p[k].ndim==2: p[k]*=(1-lr*0.01)
        p[k]-=(lr*mh/(np.sqrt(sh)+1e-8)).astype(np.float32)
    ema=loss if ema is None else 0.95*ema+0.05*loss
    if step%10==0: log['train'].append([step,round(float(ema),4)])
    if step%50==0: print(f'step {step} loss {ema:.3f} lr {lr:.5f} {time.time()-t0:.0f}s',flush=True)
log['seconds']=time.time()-t0
json.dump(log,open('log.json','w'),ensure_ascii=False)
print('DONE',flush=True)
