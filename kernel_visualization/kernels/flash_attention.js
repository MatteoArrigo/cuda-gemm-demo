// flash_attention.js: src/attention/flash_attn.cuh, FlashAttention-style forward.
{const {seq,fill,line,faint,mid,end,ink,bold,sm,kit,fig,loads,memLines,pipe,frag,consts,tint,list}=KV;
const B=2,H=16,S=2048; // example sizes
const colors={NW:'warp',NTH:'warp',w:'warp',S_KT:'mma',S_NT:'mma',O_KT:'mma',O_NT:'mma',kk:'mma',nj:'mma',kc:'mma',dj:'mma',CD:'chunk',Q_CP:'copy',KV_CP:'copy',KV_TILE:'stage',nkv:'stage',j:'stage'};
const swz=(r,c)=>c^(r&7);
const pos=(d,s)=>{const l=s.l,qd=l>>3;return{qd,g:l>>2,t:l&3,tid:s.w*32+l,rQ:s.w*16+(l&7)+8*(qd&1),cQ:2*s.kk+(qd>>1),rK:s.nj*16+(l&7)+8*(qd>>1),cK:2*s.kk+(qd&1),rV:s.kc*16+(l&7)+8*(qd&1),cV:2*s.dj+(qd>>1)}};
const nkv=(d,s)=>d.CAUSAL?Math.min(S/d.BN,Math.ceil(Math.min((s.qblk+1)*d.BM,S)/d.BN)):S/d.BN;
const needMask=(d,s)=>(s.j+1)*d.BN>S||d.CAUSAL&&s.j*d.BN+d.BN-1>s.qblk*d.BM;

function qkv(d,s){const q=10,k=kit(q),x=5,y=2,h=S/256;let b=k.r(x,y,48,B*h,fill('card',.45));const Y=y+s.b*h+s.qblk*d.BM/256,yj=y+s.b*h+s.j*d.BN/256;
 for(const z of seq(3)){const X=x+z*16;b+=k.r(X+s.h,y+s.b*h,1,h,fill('sel',.25));b+=z?k.r(X+s.h,yj,1,Math.max(d.BN/256,.3),fill('stage')):k.r(X+s.h,Y,1,d.BM/256,fill('red'));
  for(const i of seq(H))b+=k.l(X+i,y,X+i,y+B*h,line('soft',.4));b+=k.r(X,y,16,B*h,line('ink',2))+k.t(X+8,y-.5,'QKV'[z]+'  [B·S][dm]',mid,bold)}
 b+=k.l(x,y+h,x+48,y+h,line('ink',2))+seq(B).map(i=>k.t(x-.3,y+i*h+h/2,'b='+i,end,i==s.b?ink('sel'):'')+k.dv(y+i*h,y+i*h+h,x-3,'S')).join('')+k.t(x+s.h+.5,y+B*h+1.1,'h='+s.h,mid,ink('sel'));
 for(const z of seq(3))for(const i of seq(B))for(const j of seq(H))b+=k.r(x+z*16+j,y+i*h,1,h,'fill="transparent"',`data-set="b:${i},h:${j}"`);
 fig('qkv',q,55,y+B*h+1.8,'1 square = D elements','1 square = 256 tokens',b,'Packed QKV matrix')}

function head(d,s){const q=9,k=kit(q),n=S/128,D=d.D/16,y=2,bm=d.BM/128,bn=d.BN/128,Y=y+s.qblk*bm,g=3,xQ=4,xK=xQ+D+g,xS=xK+n+g,xV=xS+n+g,xO=xV+D+g,J=s.j*bn;let b='';
 const box=(x,y0,w,h,t)=>{b+=k.r(x,y0,w,h,line('ink',2))+k.t(x+w/2,y0-.6,t,mid,bold)};
 b+=k.r(xQ,Y,D,bm,fill('red'))+k.r(xK,y,n,D,fill('card',.4))+k.r(xK+J,y,bn,D,fill('stage'))+k.r(xS,Y,n,bm,fill('sel',.25))+k.r(xV,y,D,n,fill('card',.4))+k.r(xV,y+J,D,bn,fill('stage'))+k.r(xO,Y,D,bm,fill('red'));
 if(d.CAUSAL)b+=`<path d="M${xS*q} ${y*q}h${n*q}v${n*q}z" fill="var(--ink)" fill-opacity=".2"/>`+k.t(xS+n-.4,y+2,'masked',end,sm)+k.r(xS+nkv(d,s)*bn,Y,n-nkv(d,s)*bn,bm,fill('bg'));
 b+=k.r(xS+J,Y,bn,bm,fill('stage'));
 for(const i of seq(S/d.BM))for(const[x,w]of[[xQ,D],[xS,n],[xO,D]])b+=k.l(x,y+i*bm,x+w,y+i*bm,line('soft',.5));
 for(const i of seq(S/d.BN))b+=k.l(xK+i*bn,y,xK+i*bn,y+D,line('soft',.35))+k.l(xV,y+i*bn,xV+D,y+i*bn,line('soft',.35));
 box(xQ,y,D,n,'Q');box(xK,y,n,D,'Kᵀ');box(xS,y,n,n,'S → P');box(xV,y,D,n,'V');box(xO,y,D,n,'O');
 for(const[x,t]of[[xK-g/2,'·'],[xS-g/2,'='],[xV-g/2,'·'],[xO-g/2,'=']])b+=k.t(x,y+Math.min(n,8)/2+1,t,mid,'style="font-size:20px"');
 for(const i of seq(S/d.BM))b+=k.r(xQ,y+i*bm,D,bm,'fill="transparent"',`data-set="qblk:${i}"`)+k.r(xS,y+i*bm,n,bm,'fill="transparent"',`data-set="qblk:${i}"`);
 b+=k.t(xQ-.3,Y+bm/2+.4,'BM',end,ink('red'))+k.t(xK+J+bn/2,y+D+1.2,'BN',mid,ink('stage'))+k.t(xV+D+.2,y+J+bn/2+.4,'BN','',ink('stage','font-size:11px'))+k.t(xQ+D/2,y+n+1.2,'D',mid,bold)+k.t(xS+n/2,y+n+1.2,'S keys',mid,bold)+k.t(xV+D/2,y+n+1.2,'D',mid,bold)+k.t(xO+D/2,y+n+1.2,'D',mid,bold);
 fig('head',q,xO+D+1.5,y+n+1.8,'1 square = 128 tokens, or 16 along D','1 square = 128 tokens, or 16 along D',b,'One head of attention with the selected block')}

function tile(d,s){const q=13,k=kit(q),D=d.D/8,N=d.BN/8,M=d.BM/8,top=Math.max(D,N),yT=4,yM=yT+top+3,xQ=5,xS=xQ+D+2,xP=xS+N+7,xO=xP+N+3,wy=yM+2*s.w;let b='';
 const warp=(x,w)=>{b+=k.r(x,wy,w,2,fill('sel',.2))},Y=(x,y)=>{b+=k.r(x,y,2,2,fill('mark'))};
 const yK=yT+top-D,yV=yT+top-N;
 b+=k.stack(xS,yK,N,D,1,1)+k.stack(xO,yV,D,N,1,1);
 warp(xQ,D);warp(xS,N);warp(xP,N);warp(xO,D);b+=k.r(xS,yK+2*s.kk,N,2,fill('sel',.3))+k.r(xO,yV+2*s.kc,D,2,fill('sel',.3));
 Y(xQ+2*s.kk,wy);Y(xS+2*s.nj,yK+2*s.kk);Y(xS+2*s.nj,wy);Y(xP+2*s.kc,wy);Y(xO+2*s.dj,yV+2*s.kc);Y(xO+2*s.dj,wy);
 const v=(x,y,w,h,st,c,a=line)=>{for(let i=st;i<w;i+=st)b+=k.l(x+i,y,x+i,y+h,a(c,1))},hz=(x,y,w,h,st,c)=>{for(let i=st;i<h;i+=st)b+=k.l(x,y+i,x+w,y+i,faint(c,1.5))};
 v(xQ,wy,D,2,2,'mma');v(xS,wy,N,2,1,'mma');v(xP,wy,N,2,2,'mma');v(xO,wy,D,2,1,'mma');v(xS,yK,N,D,1,'mma',faint);hz(xS,yK,N,D,2,'mma');v(xO,yV,D,N,1,'mma',faint);hz(xO,yV,D,N,2,'mma');
 for(const[x,w]of[[xQ,D],[xS,N],[xP,N],[xO,D]]){for(const i of seq(d.NW))b+=k.r(x,yM+2*i,w,2,line('warp',i==s.w?3:1.3),`data-set="w:${i}"`);b+=k.r(x,yM,w,M,line('ink',2))}
 b+=k.r(xS,yK,N,D,line('ink',2))+k.r(xO,yV,D,N,line('ink',2));
 for(const i of seq(d.NW))b+=k.t(xQ-.3,yM+2*i+1.35,'w='+i,end,ink('warp','font-size:11px'));
 const sub=(x,y,w,st,m,n)=>{for(let i=0;i<w;i+=st)b+=k.t(x+i+st/2,y,i/st,mid,ink('mma','font-size:11px'));b+=k.t(x-.1,y,n+'=',end,ink('mma','font-size:11px'))};
 sub(xQ,yM-.25,D,2,0,'kk');sub(xS,yM-.25,N,2,0,'nj');sub(xP,yM-.25,N,2,0,'kc');sub(xO,yM-.25,D,2,0,'dj');
 b+=k.dh(xQ,xQ+D,yM-1.5,'D')+k.dh(xS,xS+N,yK-1.7,'BN')+k.dv(yK,yK+D,xS+N+1.7,'D','ink',1)+k.dh(xO,xO+D,yV-1.7,'D')+k.dv(yV,yV+N,xO-.7,'BN')+k.dv(yM,yM+M,xO+D+.7,'BM','ink',1)+k.dh(xP,xP+N,yM-1.5,'BN')+k.dv(wy,wy+2,xS+N+.6,'16','warp',1);
 const nm=(x,w,t,u)=>{b+=k.t(x+w/2,yM+M+1.1,t,mid,bold)+k.t(x+w/2,yM+M+2.1,u,mid,sm)};nm(xQ,D,'Q','regs qa, FP16');nm(xS,N,'S_j','regs s, FP32');nm(xP,N,'P_j','regs pa, FP16');nm(xO,D,'O','regs o, FP32');
 b+=k.t(xS-.4,yK-.3,'K_jᵀ',end,bold)+k.t(xO-.4,yV-.5,'V_j',end,bold)+k.t(xS+N+3.8,yM+M/2+1.1,'scale, mask,',mid,sm)+k.t(xS+N+3.8,yM+M/2+2.1,'softmax →',mid,sm);
 fig('tile',q,xO+D+4,yM+M+2.6,'1 square = 8 elements','1 square = 8 elements',b,'One block processing one KV tile')}

function trace(d,s){const p=pos(d,s),{tid,g,t}=p,row=s.qblk*d.BM+s.w*16+g,col=n=>s.j*d.BN+n*8+2*t,st=s.j%2,pre=`[${s.b}][${s.h}]`,L=document.getElementById('trace'),n0=2*s.nj,pk=[p.rK*d.D+swz(p.rK,p.cK)*8,p.rV*d.D+swz(p.rV,p.cV)*8];
 const cp=(A,first,off)=>i=>{const v=tid+i*d.NTH,r=Math.floor(v/d.CD),c=v%d.CD;return`<code>${A}${pre}[${first+r}][${c*8}..${c*8+7}] → ${A}s[${off+r*d.D+swz(r,c)*8}]</code>`};
 L.innerHTML=tint([`<b>Identity.</b> <code>tid = w·32 + lane = ${tid}</code>, block <code>(x, y, z) = (${d.CAUSAL?S/d.BM-1-s.qblk:s.qblk}, ${s.h}, ${s.b})</code>${d.CAUSAL?' (x is reversed: longest blocks start first)':''}. My query rows: ${row} and ${row+8}.`,
 `<b>Prologue.</b> Copy my part of Q:<br>${list(d.Q_CP,cp('Q',s.qblk*d.BM,0),2)}<br>then ldmatrix it into qa[S_KT][4], where it stays for the whole loop.`,
 `<b>Tile j=${s.j} is in stage j &amp; 1 = ${st}</b> (${s.j?'issued at j='+(s.j-1):'issued in the prologue'}):<br>${list(d.KV_CP,cp('K',s.j*d.BN,st*d.KV_TILE),2)}<br>and the same chunks of V.`,
 `<b>S = Q·Kᵀ.</b> I address K row ${p.rK}, chunk ${p.cK}: <code>k_s[${pk[0]}]</code>. I get scores of queries ${row}, ${row+8} against keys ${col(n0)}, ${col(n0)+1} in s[${n0}], and ${col(n0+1)}, ${col(n0+1)+1} in s[${n0+1}].`,
 `<b>Scale and mask.</b> x = s · log2(e)/√D. need_mask = ${needMask(d,s)}${needMask(d,s)&&d.CAUSAL?`: of those, key ${col(n0)} is ${col(n0)>row?'masked':'kept'} for query ${row}`:' for this tile'}.`,
 `<b>O += P·V.</b> Pack s[2kc], s[2kc+1] into pa[4], address V row ${p.rV}, chunk ${p.cV}: <code>v_s[${pk[1]}]</code>, accumulate into o[${2*s.dj}], o[${2*s.dj+1}].`,
 `<b>After the last tile</b>, reduce lrow over my quad, multiply by 1/l, store as FP16: ${[0,8].map(h=>`<code>O${pre}[${row+h}][${2*s.dj*8+2*t}..${2*s.dj*8+2*t+1}]</code>`).join(', ')} and the other o tiles.`].map(x=>`<li>${x}</li>`).join(''),colors)}

KV.register({id:'flash-attention',tab:'Fused flash attention',title:'Fused flash attention: softmax(QKᵀ/√D)·V',colors,
 intro:`Q, K, V, O in FP16; scores, statistics and accumulators in FP32. Example: B = ${B} sequences, S = ${S} tokens, H = ${H} heads, dm = H·D. Only Q, K, V, O exist in global memory: S and P live in registers, one tile at a time. Colours: <b class="c-warp">warps</b>, <b class="c-mma">mma subtiles and k16 steps</b>, <b class="c-chunk">16 B chunks</b>, <b class="c-copy">copies</b>, <b class="c-stage">KV tiles and stages</b>, <b class="c-red">selected block or thread</b>.`,
 params:{D:[64,128],BM:[64,128],BN:[32,64],CAUSAL:[false,true]},defaults:{D:64,BM:128,BN:64,CAUSAL:false},
 presets:[[64,128,64,false],[64,64,32,true],[128,128,64,false],[128,64,32,true]],presetName:a=>`D=${a[0]}, ${a[3]?'causal':'full'}: ${a[1]}×${a[2]}`,
 sel:{b:{v:1},h:{v:6},qblk:{v:5},j:{v:2},w:{v:2,t:'w (warp)'},l:{v:13,t:'lane'},kk:{v:1},nj:{v:1},kc:{v:1},dj:{v:2}},
 max:(d,s)=>({b:B-1,h:H-1,qblk:S/d.BM-1,j:nkv(d,s)-1,w:d.NW-1,l:31,kk:d.S_KT-1,nj:d.S_NT/2-1,kc:d.O_KT-1,dj:d.O_NT/2-1}),
 derive(c){const{D,BM,BN}=c,NW=BM/16,NTH=NW*32,CD=D/8;return{...c,NW,NTH,CD,S_KT:D/16,S_NT:BN/8,O_KT:BN/16,O_NT:D/8,Q_CP:BM*CD/NTH,KV_CP:BN*CD/NTH,KV_TILE:BN*D,smem:(BM*D+4*BN*D)*2}},
 ok:d=>Number.isInteger(d.Q_CP)&&Number.isInteger(d.KV_CP)&&d.O_KT*2==d.S_NT,
 html:`<section><h2>QKV = X·[W_Q W_K W_V], packed</h2><div class="scroll" id="qkv"></div><p class="cap">The decoder layer passes this layout with strides, without copies: token = 3·dm, head = D, batch = S·3·dm. The block handles one (b, h). <b class="c-red">Red</b>: its BM query rows. Purple: KV tile j. Click to change sequence and head.</p></section>
<section><h2>One head: a block owns BM rows of O</h2><div class="scroll" id="head"></div><p class="cap">Grid = (S/BM, H, B) = (qblk, h, b). D is not split: every column of O needs all the scores of its row. The block walks the nkv tiles of K and V. Causal: tiles fully right of the diagonal are skipped (blank). Click a row to change qblk.</p></section>
<section><h2>One block, one KV tile</h2><div class="scroll" id="tile"></div><p class="cap">Each warp owns 16 query rows. Yellow: the pieces enlarged below. S_KT × S_NT mma for S, then O_KT × O_NT for O. In shared memory K is stored [BN][D]; it is drawn transposed here.</p></section>
<section><h2>Constants</h2><div id="const"></div></section>
<section><h2>Pipeline: K and V in 2 stages</h2><div class="scroll" id="pipe"></div><p class="cap">L<i>j</i>: async copy of tiles K_j and V_j, always together. C<i>j</i>: everything done with them. Red line: <code>cp_async_wait&lt;0&gt;</code> + <code>__syncthreads</code>. In the prologue, <code>wait&lt;1&gt;</code> only requires Q; L0 may still be in flight.</p></section>
<section class="text"><h2>One iteration of j</h2><ol><li><b>S = Q·Kᵀ</b>: for each kk, for each nj: one ldmatrix of K, two mma into s[S_NT][4].</li><li><b>Scale</b> by log2(e)/√D, so exp becomes one <code>ex2</code>. Set −∞ where masked.</li><li><b>Row max</b> m: over my own scores, then over the 4 lanes of the quad (<code>shfl_xor</code> 1, 2). m_new = max(m_old, m).</li><li><b>Rescale the past</b>: α = 2^(m_old − m_new); l ← α·l, o ← α·o.</li><li><b>P</b> = 2^(x − m_new), and l ← l + my part of the row sum. It is reduced over the quad only once, at the end.</li><li><b>O += P·V</b>: for each kc, pack P to FP16 in pa[4]; for each dj: one ldmatrix.trans of V, two mma.</li></ol></section>
<section><h2>Who copies what: cp.async</h2><div class="row"><div><b>Qs</b><div class="scroll" id="lq"></div></div><div><b>Ks (and Vs), one stage</b><div class="scroll" id="lk"></div></div></div><p class="cap">idx = tid + i·NTH, r = idx / CD, c = idx % CD. Turquoise: selected warp. Red: selected thread, drawn taller than scale. Logical positions, before the swizzle.</p></section>
<section><h2>Swizzle, in 128 B shared-memory lines</h2><div class="scroll" id="sk"></div><p class="cap" id="ck"></p></section>
<section><h2>First GEMM in registers: S = Q·Kᵀ</h2><div class="scroll" id="f1"></div><p class="cap">Cell number = lane that receives the element. <b class="c-red">Red</b>: what the lane receives. <b class="c-mma">Blue outline</b>: the 8 FP16 whose address it supplies. K rows are contiguous along d, already what mma wants from B, so ldmatrix is plain. Drawn transposed, a K row is vertical. Click a cell to select its lane.</p></section>
<section><h2>Second GEMM in registers: O += P·V</h2><div class="scroll" id="f2"></div><p class="cap">P has no blue outline: it is not loaded. Two adjacent s tiles have exactly the layout of an A fragment (same red cells as S on the left), so packing to FP16 in place is enough. V needs ldmatrix.trans. lane moves red and blue; kk, nj, kc, dj move the yellow squares and the edge indices.</p></section>
<section class="text"><h2>One thread, start to finish</h2><ol id="trace"></ol></section>`,
 draw(d,s){const p=pos(d,s),L=document.getElementById.bind(document),n=nkv(d,s);qkv(d,s);head(d,s);tile(d,s);
  L('const').innerHTML=consts([['NW','warp','BM / 16',d.NW,'warps / block'],['NTH','warp','NW · 32',d.NTH,'threads / block'],['S_KT','mma','D / 16',d.S_KT,'k16 steps / S tile'],['S_NT','mma','BN / 8',d.S_NT,'n8 subtiles / warp (S)'],['O_KT','mma','BN / 16',d.O_KT,'k16 steps / O update'],['O_NT','mma','D / 8',d.O_NT,'n8 subtiles / warp (O)'],['CD','chunk','D / 8',d.CD,'chunks / row (Q, K, V)'],['Q_CP','copy','BM·CD / NTH',d.Q_CP,'cp.async / thread'],['KV_CP','copy','BN·CD / NTH',d.KV_CP,'cp.async / thread / tile, K and V each'],['KV_TILE','stage','BN · D',d.KV_TILE,'FP16 / stage, K and V each'],['nkv','stage',d.CAUSAL?'min(S, (qblk+1)·BM) / BN':'S / BN',n,'KV tiles / block'],['smem','stage','(BM·D + 4·BN·D) · 2 B',d.smem/1024,'KB / block']]);
  pipe('pipe',{S:2,n,cur:s.j,ix:'j',key:'j',stages:'2',reg:(k,x,y,T,xe,a)=>k.t(x-.4,y+1.3,'Qs',end,ink('sel'))+k.r(x,y,xe-x,2,line('ink',1))+(a?k.t(x+.4,y+1.3,'Q stays in registers: qa[S_KT][4]'):k.r(x+.2,y+.3,3.6,1.4,fill('load')+' stroke="var(--ink)"')+k.t(x+.5,y+1.35,'copy Q','',bold)+k.l(x+4,y-.1,x+4,y+2.1,line('red',2.2,'5 3'))+k.r(x+4.2,y+.3,2.7,1.4,fill('calc')+' stroke="var(--ink)"')+k.t(x+5.5,y+1.35,'→ qa',mid,bold)+k.t(x+T+.4,y+1.3,'Q stays in registers: qa[S_KT][4]'))});
  const cw=1,o={C:d.CD,NT:d.NTH,w:s.w,tid:p.tid,cw,Cn:'CD',hs:'1 square = 8 FP16'};
  loads('lq',{...o,R:d.BM,n:d.Q_CP,rh:1/8,Rn:'BM',vs:'1 square = 8 rows',label:'Q chunks copied by the selected thread'});loads('lk',{...o,R:d.BN,n:d.KV_CP,rh:1/8,Rn:'BN',vs:'1 square = 8 rows',label:'K chunks copied by the selected thread'});
  memLines('sk',{per:d.CD,r0:p.rK&~7,c:p.cK,lane0:8*p.qd,sel:s.l&7,phys:swz});
  L('ck').innerHTML=tint(`<b>Ks</b>, logical chunk c=${p.cK}; Qs and Vs use the same rule. A row is D FP16 = ${d.D/64} line(s), so every row starts at slot 0. Physical chunk = <code>c ^ (r &amp; 7)</code>. Coloured: the 8 rows of one 8×8 matrix, read together by 8 lanes. Same column = same 4 banks.`,colors);
  const q0=s.w*16;
  frag('f1',{q:16,lane:s.l,key:'l',A:{t:`qa[kk=${s.kk}], from Qs`,H:'d',h0:16*s.kk,V:'r',v0:q0,addr:1},B:{t:`b0, b1 from Ks (nj=${s.nj})`,H:'key',h0:16*s.nj,V:'d',v0:16*s.kk},C:[`s[${2*s.nj}]`,`s[${2*s.nj+1}]`],mini:{KT:d.S_KT,MI:1,NN:d.S_NT/2,kt:s.kk,mi:0,nn:s.nj,t:'position in the warp slab 16×BN'}});
  frag('f2',{q:16,lane:s.l,key:'l',A:{t:`pa, packed from s[${2*s.kc}], s[${2*s.kc+1}]`,H:'key',h0:16*s.kc,V:'r',v0:q0},B:{t:`v0, v1 from Vs (dj=${s.dj})`,H:'d',h0:16*s.dj,V:'key',v0:16*s.kc,trans:1},C:[`o[${2*s.dj}]`,`o[${2*s.dj+1}]`],mini:{KT:d.O_KT,MI:1,NN:d.O_NT/2,kt:s.kc,mi:0,nn:s.dj,t:'position in the warp slab 16×D'}});
  trace(d,s)},_test:{swz,pos,nkv}});}
