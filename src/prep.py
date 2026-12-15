import re, collections, json, numpy as np
t=open('/home/claude/data/dq/2000-8.txt','rb').read().decode('latin-1')
t=t[t.find('El ingenioso hidalgo don Quijote de la Mancha'):t.rfind('\nFin\n')]
t=t.replace('\r','')
paras=[re.sub(r'\s+',' ',p).strip() for p in re.split(r'\n\s*\n',t)]
paras=[p for p in paras if p]
t='\n'.join(paras)
c=collections.Counter(t)
keep=sorted(ch for ch,n in c.items() if n>=60)
drop={ch:n for ch,n in c.items() if n<60}
print('dropped',drop)
t=''.join(ch for ch in t if ch in set(keep))
print('chars',len(t),'vocab',len(keep)); print(''.join(keep))
ids=np.array([keep.index(ch) for ch in t],dtype=np.uint8)
n=int(len(ids)*0.95)
np.save('train.npy',ids[:n]); np.save('val.npy',ids[n:])
json.dump(keep,open('vocab.json','w'),ensure_ascii=False)
print(t[3000:3400])
