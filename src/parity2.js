const GPT=require('./engine2.js');const fs=require('fs');global.atob=s=>Buffer.from(s,'base64').toString('binary');
const m=JSON.parse(fs.readFileSync('model.json'));const M=GPT.load(m);
const txt='En un lugar de la Mancha, de cuyo nombre';const ids=[...txt].map(c=>m.vocab.indexOf(c));
const S=new GPT.Session(M);let r;const t=Date.now();for(const i of ids)r=S.feed(i);console.log('ms total',Date.now()-t);
const ref=JSON.parse(fs.readFileSync('js_logits.json'));const V=m.cfg.V,T=ids.length;let mx=0;
for(let i=0;i<V;i++)mx=Math.max(mx,Math.abs(r.logits[i]-ref.lg[(T-1)*V+i]));
let ma=0;for(let j=0;j<T;j++)ma=Math.max(ma,Math.abs(r.att[2][1][j]-ref.a[(T-1)*T+j]));
console.log('incremental vs completo: logits',mx,'atención',ma);
// rendimiento: 300 caracteres con desbordamiento de contexto
const t2=Date.now();for(let i=0;i<300;i++)S.feed(5);console.log('300 tokens ms',Date.now()-t2,'n',S.n);
