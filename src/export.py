import numpy as np, json, base64, sys
from gpt import forward
ck=sys.argv[1]; p=dict(np.load(ck)); cfg=json.load(open('log.json'))['config']
names=list(p.keys()); man=[]; F=[]; Q=[]; deq={}
for n in names:
    w=p[n].astype(np.float32)
    if w.ndim==2:
        s=np.abs(w).max(1)/127+1e-12; q=np.clip(np.round(w/s[:,None]),-127,127).astype(np.int8)
        man.append([n,list(w.shape),1]); F.append(s.astype(np.float32)); Q.append(q.ravel()); deq[n]=q.astype(np.float32)*s[:,None]
    else:
        man.append([n,list(w.shape),0]); F.append(w); deq[n]=w
Fb=np.concatenate(F).astype('<f4').tobytes(); Qb=np.concatenate(Q).tobytes()
json.dump({'cfg':cfg,'vocab':json.load(open('vocab.json')),'man':man,'F':base64.b64encode(Fb).decode(),'Q':base64.b64encode(Qb).decode()},open('model.json','w'),ensure_ascii=False)
# pérdida en validación: float32 vs int8
va=np.load('val.npy').astype(np.int64); r=np.random.default_rng(123); T=cfg['T']
ix=r.integers(0,len(va)-T-1,64); x=np.stack([va[i:i+T] for i in ix]); y=np.stack([va[i+1:i+T+1] for i in ix])
H,L=cfg['H'],cfg['L']
print('val float32',forward(p,x,H,L,y)[0],'val int8',forward(deq,x,H,L,y)[0],'bytes',len(Fb),len(Qb))
np.savez('deq.npz',**deq)
