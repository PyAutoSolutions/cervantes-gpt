const GPT=(()=>{
const b64=s=>{const b=atob(s),u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);return u};
function load(m){const F=new Float32Array(b64(m.F).buffer),Q=new Int8Array(b64(m.Q).buffer),P={};let fo=0,qo=0;
 for(const[n,sh,q]of m.man){if(q){const[R,K]=sh,w=new Float32Array(R*K);for(let r=0;r<R;r++){const s=F[fo+r];for(let c=0;c<K;c++)w[r*K+c]=Q[qo+r*K+c]*s}fo+=R;qo+=R*K;P[n]=w}
 else{const k=sh[0];P[n]=F.slice(fo,fo+k);fo+=k}}
 return{P,cfg:m.cfg,vocab:m.vocab}}
function vm(x,W,K,N){const o=new Float32Array(N);for(let k=0;k<K;k++){const a=x[k],wk=k*N;for(let j=0;j<N;j++)o[j]+=a*W[wk+j]}return o}
function ln(x,g,b){const C=x.length;let mu=0;for(let c=0;c<C;c++)mu+=x[c];mu/=C;let v=0;for(let c=0;c<C;c++){const d=x[c]-mu;v+=d*d}const r=1/Math.sqrt(v/C+1e-5),o=new Float32Array(C);for(let c=0;c<C;c++)o[c]=(x[c]-mu)*r*g[c]+b[c];return o}
class Session{constructor(M){this.M=M;const{C,L,T}=M.cfg;this.K=[...Array(L)].map(()=>new Float32Array(T*C));this.Vc=[...Array(L)].map(()=>new Float32Array(T*C));this.n=0;this.hist=[]}
 feed(id){const{P,cfg}=this.M,{C,L,H,T,V}=cfg;
  if(this.n===T){const keep=this.hist.slice(-(T>>1));this.n=0;this.hist=[];for(const k of keep)this._f(k)}
  return this._f(id)}
 _f(id){const{P,cfg}=this.M,{C,L,H,V}=cfg,D=C/H,sc=1/Math.sqrt(D),pos=this.n;this.hist.push(id);
  const x=new Float32Array(C);for(let c=0;c<C;c++)x[c]=P.wte[id*C+c]+P.wpe[pos*C+c];const att=[];
  for(let l=0;l<L;l++){const h=ln(x,P[l+'.ln1_g'],P[l+'.ln1_b']),qkv=vm(h,P[l+'.wqkv'],C,3*C),K=this.K[l],Vv=this.Vc[l];
   for(let c=0;c<C;c++){K[pos*C+c]=qkv[C+c];Vv[pos*C+c]=qkv[2*C+c]}
   const y=new Float32Array(C),A=[];
   for(let hh=0;hh<H;hh++){const a=new Float32Array(pos+1);let mx=-1e30;
    for(let j=0;j<=pos;j++){let s=0;for(let d=0;d<D;d++)s+=qkv[hh*D+d]*K[j*C+hh*D+d];a[j]=s*sc;if(a[j]>mx)mx=a[j]}
    let z=0;for(let j=0;j<=pos;j++){a[j]=Math.exp(a[j]-mx);z+=a[j]}
    for(let j=0;j<=pos;j++){a[j]/=z;for(let d=0;d<D;d++)y[hh*D+d]+=a[j]*Vv[j*C+hh*D+d]}A.push(a)}
   att.push(A);const o=vm(y,P[l+'.wo'],C,C);for(let c=0;c<C;c++)x[c]+=o[c];
   const a1=vm(ln(x,P[l+'.ln2_g'],P[l+'.ln2_b']),P[l+'.w1'],C,4*C),k=Math.sqrt(2/Math.PI);
   for(let i=0;i<a1.length;i++){const v=a1[i];a1[i]=0.5*v*(1+Math.tanh(k*(v+0.044715*v*v*v)))}
   const m2=vm(a1,P[l+'.w2'],4*C,C);for(let c=0;c<C;c++)x[c]+=m2[c]}
  this.n++;return{logits:vm(ln(x,P.lnf_g,P.lnf_b),P.wout,C,V),att,ctx:this.hist.slice()}}}
function softmax(lg,temp=1){const V=lg.length,p=new Float32Array(V);let mx=-1e30;for(let i=0;i<V;i++)mx=Math.max(mx,lg[i]/temp);let z=0;for(let i=0;i<V;i++){p[i]=Math.exp(lg[i]/temp-mx);z+=p[i]}for(let i=0;i<V;i++)p[i]/=z;return p}
return{load,Session,softmax}})();
if(typeof module!=='undefined')module.exports=GPT;
