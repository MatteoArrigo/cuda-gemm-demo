// node test.js: checks the index maps used by the drawings against a simulation of the instructions.
const fs=require('fs'),vm=require('vm'),path=require('path'),assert=require('assert');
const ctx=vm.createContext({console});for(const f of['lib.js','kernels/k10.js','kernels/flash_attention.js'])vm.runInContext(fs.readFileSync(path.join(__dirname,f),'utf8').replace(/^const KV=/m,'var KV='),ctx);
const KV=ctx.KV,[k10,fa]=KV.pages,seq=KV.seq;
const all=p=>Object.keys(p.params).reduce((a,k)=>a.flatMap(o=>p.params[k].map(v=>({...o,[k]:v}))),[{}]).map(c=>p.derive(c)).filter(d=>p.ok(d));
// smem holding "row,col" labels, written the way cp.async does
const fillMem=(R,W,phys)=>{const m=Array(R*W);for(let r=0;r<R;r++)for(let c=0;c<W/8;c++)for(let e=0;e<8;e++){const a=r*W+phys(r,c)*8+e;assert(m[a]===undefined,'chunk written twice');m[a]=[r,c*8+e]}return m};
// ldmatrix.x4: lane 8q+i gives the address of row i of matrix q; lane l receives, from matrix q, row l/4, elements 2(l%4), +1
const ldmatrix=(m,addr,trans)=>{const M=seq(4).map(q=>seq(8).map(i=>m.slice(addr(8*q+i),addr(8*q+i)+8)));return l=>M.map(x=>[0,1].map(e=>{const a=l>>2,b=2*(l&3)+e;return trans?x[b][a]:x[a][b]}))};
const slots=(m,addr)=>{for(const q of seq(4))assert.equal(new Set(seq(8).map(i=>addr(8*q+i)/8%8)).size,8,'bank conflict')};
let n=0;
for(const d of all(k10)){const{physA,physB,pos}=k10._test,A=fillMem(d.BM,d.BK,(r,c)=>physA(d,r,c)),B=fillMem(d.BK,d.BN,physB);
 for(const w of[0,d.NW-1])for(const mi of[0,d.MI-1])for(const nj of[0,d.NI/2-1])for(const kk of[0,d.BK-16]){
  const P=l=>pos(d,{w,l,mi,nj,kk}),aA=l=>{const p=P(l);return p.rA*d.BK+physA(d,p.rA,p.cA)*8},aB=l=>{const p=P(l);return p.rB*d.BN+physB(p.rB,p.cB)*8};slots(A,aA);slots(B,aB);
  const fa_=ldmatrix(A,aA),fb=ldmatrix(B,aB,1),r0=P(0).wm*d.WM+mi*16,c0=P(0).wn*d.WN+nj*16;
  for(const l of seq(32)){const a=KV.addrRow(l);assert.deepEqual(A[aA(l)],[r0+a.row,kk+a.col]);assert.deepEqual(B[aB(l)],[kk+a.row,c0+a.col]);
   for(const q of seq(4)){for(const[r,k]of fa_(l)[q]){assert.equal(KV.laneA(r-r0,k-kk),l);assert.equal((r-r0>7)+2*(k-kk>7),q)}
    for(const[k,c]of fb(l)[q]){assert.equal(KV.laneB(k-kk,c-c0),l);assert.equal((k-kk>7)+2*(c-c0>7),q)}}}n++}}
for(const d of all(fa)){const{swz,pos}=fa._test,Q=fillMem(d.BM,d.D,swz),K=fillMem(d.BN,d.D,swz);
 for(const w of[0,d.NW-1])for(const kk of seq(d.S_KT))for(const nj of seq(d.S_NT/2))for(const kc of seq(d.O_KT))for(const dj of seq(d.O_NT/2)){
  const P=l=>pos(d,{w,l,kk,nj,kc,dj}),ad=(r,c)=>r*d.D+swz(r,c)*8,aQ=l=>ad(P(l).rQ,P(l).cQ),aK=l=>ad(P(l).rK,P(l).cK),aV=l=>ad(P(l).rV,P(l).cV);slots(Q,aQ);slots(K,aK);slots(K,aV);
  const q_=ldmatrix(Q,aQ),k_=ldmatrix(K,aK),v_=ldmatrix(K,aV,1);
  for(const l of seq(32)){const e=KV.addrKey(l),a=KV.addrRow(l);assert.deepEqual(K[aK(l)],[nj*16+e.key,kk*16+e.d]);assert.deepEqual(K[aV(l)],[kc*16+a.row,dj*16+a.col]);
   for(const m of seq(4)){for(const[r,x]of q_(l)[m])assert.equal(KV.laneA(r-w*16,x-kk*16),l);
    for(const[key,x]of k_(l)[m]){assert.equal(KV.laneB(x-kk*16,key-nj*16),l);assert.equal((x-kk*16>7)+2*(key-nj*16>7),m)}
    for(const[key,x]of v_(l)[m]){assert.equal(KV.laneB(key-kc*16,x-dj*16),l);assert.equal((key-kc*16>7)+2*(x-dj*16>7),m)}}}n++}}
console.log(`ok: ${all(k10).length} kernel 10 and ${all(fa).length} attention configurations, ${n} ldmatrix/mma steps`);
