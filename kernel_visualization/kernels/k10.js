// k10.js: src/1_gemm/kernels/10_mma_ptx.cuh with EDGE=0, GROUP=0, EPI=0.
{const {seq,fill,line,faint,mid,end,ink,bold,sm,kit,fig,loads,memLines,pipe,frag,consts,tint,list}=KV;
const G=2048,LIM=99*1024; // example M = N = K; largest dynamic smem per block
const colors={WM:'warp',WN:'warp',WARPS_N:'warp',NT:'warp',warp_m:'warp',warp_n:'warp',MI:'mma',NI:'mma',mi:'mma',ni:'mma',nj:'mma',kk:'mma',CA:'chunk',CB:'chunk',RPL:'chunk',A_CP:'copy',B_CP:'copy',STAGES:'stage',A_STAGE:'stage',B_STAGE:'stage',numK:'stage',kt:'stage'};
const physA=(d,r,c)=>c^(Math.floor(r/d.RPL)%d.CA),physB=(r,c)=>c^(r&7);
const pos=(d,s)=>{const wm=Math.floor(s.w/d.WARPS_N),wn=s.w%d.WARPS_N,l=s.l,q=l>>3;return{wm,wn,q,g:l>>2,t:l&3,tid:s.w*32+l,rA:wm*d.WM+s.mi*16+(l&7)+8*(q&1),cA:s.kk/8+(q>>1),rB:s.kk+(l&7)+8*(q&1),cB:wn*d.WN/8+2*s.nj+(q>>1)}};

function whole(d,s){const q=9,k=kit(q),u=128,n=G/u,x=[4,25,46],y=2,bm=d.BM/u,bn=d.BN/u,bk=d.BK/u,kt=s.kt*bk,Y=y+s.bm*bm,X2=x[2]+s.bn*bn;let b='';
 for(const i of seq(G/d.BM))b+=k.l(x[0],y+i*bm,x[0]+n,y+i*bm,line('soft',.6));for(const i of seq(G/d.BN))b+=k.l(x[0]+i*bn,y,x[0]+i*bn,y+n,line('soft',.6));
 b+=k.r(x[0]+s.bn*bn,Y,bn,bm,fill('sel',.8))+k.r(x[1],Y,n,bm,fill('sel',.25))+k.r(x[1]+kt,Y,bk,bm,fill('stage'))+k.r(X2,y,bn,n,fill('sel',.25))+k.r(X2,y+kt,bn,bk,fill('stage'));
 ['C [M][N]','A [M][K]','B [K][N]'].forEach((t,i)=>b+=k.r(x[i],y,n,n,line('ink',2))+k.t(x[i]+n/2,y-.6,t,mid,bold)+k.t(x[i]+n/2,y+n+2.5,i?'FP16':'FP32',mid,sm));
 for(const i of seq(G/d.BM))for(const j of seq(G/d.BN))b+=k.r(x[0]+j*bn,y+i*bm,bn,bm,'fill="transparent"',`data-set="bm:${i},bn:${j}"`);
 b+=k.t(22.7,y+8.6,'=',mid,'style="font-size:22px"')+k.t(43.5,y+8.6,'×',mid,'style="font-size:22px"')+k.t(x[0]-.3,Y+bm/2+.45,'BM',end,ink('ink'))+k.t(x[1]-.3,Y+bm/2+.45,'BM',end,ink('ink'))
  +k.t(X2+bn/2,y+n+1.2,'BN',mid,ink('ink'))+k.t(x[0]+(s.bn+.5)*bn,y+n+1.2,'BN',mid,ink('ink'))+k.t(x[1]+kt+bk/2,y+n+1.2,'BK',mid,ink('stage'))+k.t(x[2]+n+.3,y+kt+bk/2+.45,'BK','',ink('stage'));
 fig('whole',q,65.5,y+n+3,'1 square = 128 elements','1 square = 128 elements',b,'C, A and B with the selected block')}

function block(d,s){const q=14,k=kit(q),K=d.BK/8,Z=d.STAGES-1,xA=4,xC=xA+K+Z+4,yB=3,yC=yB+K+Z+3,W=d.BN/8,H=d.BM/8,ww=d.WN/8,wh=d.WM/8,p=pos(d,s),x0=xC+p.wn*ww,y0=yC+p.wm*wh;let b=k.stack(xA,yC,K,H,Z)+k.stack(xC,yB,W,K,Z);
 b+=k.r(xA,y0,K,wh,fill('sel',.18))+k.r(xA+s.kk/8,y0,2,wh,fill('sel',.4))+k.r(x0,yB,ww,K,fill('sel',.18))+k.r(x0,yB+s.kk/8,ww,2,fill('sel',.4))+k.r(x0,y0,ww,wh,fill('sel',.12));
 b+=k.r(x0+2*s.nj,y0+2*s.mi,2,2,fill('mark'))+k.r(xA+s.kk/8,y0+2*s.mi,2,2,fill('mark'))+k.r(x0+2*s.nj,yB+s.kk/8,2,2,fill('mark'));
 for(const i of seq(K-1))b+=k.l(xA+i+1,yC,xA+i+1,yC+H,faint('chunk'));for(const i of seq(W-1))b+=k.l(xC+i+1,yB,xC+i+1,yB+K,faint('chunk'));
 for(const i of seq(K/2))if(i)b+=k.l(xC,yB+2*i,xC+W,yB+2*i,faint('mma',1.5));
 for(const i of seq(K/2))b+=k.t(xA+2*i+1,yC-.25,16*i,mid,ink('mma','font-size:11px'))+k.t(xC-.3,yB+2*i+1.3,(i?'':'kk=')+16*i,end,ink('mma','font-size:11px'));b+=k.t(xA-.2,yC-.25,'kk=',end,ink('mma','font-size:11px'));
 for(const i of seq(d.MI))b+=k.l(x0,y0+2*i,x0+ww,y0+2*i,line('mma'))+k.t(xC-.3,y0+2*i+1.3,'mi='+i,end,ink('mma','font-size:11px'));
 for(const i of seq(d.NI))b+=k.l(x0+i,y0,x0+i,y0+wh,line('mma'))+k.t(x0+i+.5,yC-.25,i,mid,ink('mma','font-size:11px'));b+=k.t(x0-.1,yC-.25,'ni=',end,ink('mma','font-size:11px'));
 for(const i of seq(d.NW)){const m=Math.floor(i/d.WARPS_N),n=i%d.WARPS_N,X=xC+n*ww,Y=yC+m*wh;if(i!=s.w){b+=k.t(X+.25,Y+1,'w='+i,'',ink('warp'));if(ww>=8&&wh>=4)b+=k.t(X+.25,Y+2,'warp_m='+m,'',sm)+k.t(X+.25,Y+2.9,'warp_n='+n,'',sm)}
  b+=k.r(X,Y,ww,wh,line('warp',i==s.w?3.5:1.8),`data-set="w:${i}"`)}
 b+=k.r(xA,yC,K,H,line('ink',2))+k.r(xC,yB,W,K,line('ink',2))+k.r(xC,yC,W,H,line('ink',2));
 b+=k.dv(yC,yC+H,xA-.7,'BM')+k.dh(xA,xA+K,yC-1.5,'BK')+k.dh(xC,xC+W,yB-.7,'BN')+k.dv(yB,yB+K,xC+W+Z+.7,'BK','ink',1)+k.dv(y0,y0+wh,xC+W+.7,'WM','warp',1)+k.dh(x0,x0+ww,yC+H+1.7,'WN','warp');
 b+=k.t(xA+K/2,yC+H+Z+1.1,'As',mid,bold)+k.t(xA+K/2,yC+H+Z+2.1,'× STAGES',mid,ink('stage'))+k.t(xC-.3,yB-.5,'Bs × STAGES',end,ink('stage'))+k.t(xC+W/2,yC+H+3.1,'C tile: BM×BN, FP32',mid,bold);
 fig('block',q,xC+W+Z+4,yC+H+Math.max(3,Z+2)+.6,'1 square = 8 elements','1 square = 8 elements',b,'Block tiles divided among warps')}

function trace(d,s){const p=pos(d,s),{tid,wm,wn,g,t}=p,sl=s.kt%d.STAGES,K=s.kt*d.BK,pA=physA(d,p.rA,p.cA),pB=physB(p.rB,p.cB),n0=2*s.nj,R=s.bm*d.BM+wm*d.WM+s.mi*16+g,C=n=>s.bn*d.BN+wn*d.WN+n*8+2*t;
 const la=i=>{const v=tid+i*d.NT,r=Math.floor(v/d.CA),c=v%d.CA;return`<code>A[${s.bm*d.BM+r}][${K+c*8}..${K+c*8+7}] → As[${sl*d.A_STAGE+r*d.BK+physA(d,r,c)*8}]</code>`},lb=i=>{const v=tid+i*d.NT,r=Math.floor(v/d.CB),c=v%d.CB;return`<code>B[${K+r}][${s.bn*d.BN+c*8}..${s.bn*d.BN+c*8+7}] → Bs[${sl*d.B_STAGE+r*d.BN+physB(r,c)*8}]</code>`};
 document.getElementById('trace').innerHTML=tint([`<b>Identity.</b> <code>tid = w·32 + l = ${tid}</code>, warp_m = ${wm}, warp_n = ${wn}.`,
 `<b>Copy tile kt=${s.kt} into stage ${sl}</b> (${s.kt<d.STAGES-1?'issued in the prologue':'issued at kt='+(s.kt-d.STAGES+1)}), 8 FP16 per cp.async:<br>${list(d.A_CP,la)}<br>${list(d.B_CP,lb)}`,
 `<b>Wait.</b> <code>cp_async_wait&lt;STAGES−2&gt;</code> covers my own copies, <code>__syncthreads</code> the other threads'.`,
 `<b>Give ldmatrix an address</b> (blue). A: row ${p.rA}, chunk ${p.cA} → physical ${pA}: <code>a[${p.rA*d.BK+pA*8}]</code>. B: row ${p.rB}, chunk ${p.cB} → physical ${pB}: <code>b[${p.rB*d.BN+pB*8}]</code>`,
 `<b>Receive other elements</b> (red). fa[mi]: A rows ${R}, ${R+8}, k = ${[0,1,8,9].map(z=>K+s.kk+2*t+z).join(', ')}. fb[ni]: the same four k, at B column ${s.bn*d.BN+wn*d.WN+n0*8+g} for ni=${n0} and ${s.bn*d.BN+wn*d.WN+n0*8+8+g} for ni=${n0+1}.`,
 `<b>Compute.</b> MI·NI mma per kk step, BK/16 steps per tile, numK tiles. The accumulators never leave the registers.`,
 `<b>Store</b> as float2: ${[n0,n0+1].flatMap(n=>[0,8].map(h=>`<code>C[${R+h}][${C(n)}..${C(n)+1}]</code>`)).join(', ')}.`].map(x=>`<li>${x}</li>`).join(''),colors)}

KV.register({id:'k10',tab:'Kernel 10: GEMM',title:'Kernel 10: cp.async + ldmatrix + mma.sync',colors,
 intro:`C = αAB + βC, A and B in FP16, C in FP32. Shown: EDGE=0, GROUP=0, EPI=0, with M = N = K = ${G} as an example. Colours: <b class="c-warp">warps</b>, <b class="c-mma">mma subtiles (16×8)</b>, <b class="c-chunk">16 B chunks</b>, <b class="c-copy">copies</b>, <b class="c-stage">stages and k-tiles</b>, <b class="c-red">selected thread</b>.`,
 params:{BM:[64,128,256],BN:[64,128,256],BK:[16,32,64],WM:[16,32,64,128],WN:[16,32,64,128],STAGES:[2,3,4,5]},defaults:{BM:256,BN:128,BK:32,WM:64,WN:64,STAGES:3},
 presets:[[256,128,32,64,64,3],[128,128,32,64,32,4],[128,128,32,64,32,2],[128,128,32,64,32,3],[128,128,32,64,64,3],[128,256,32,64,64,3],[128,128,64,64,32,3],[128,128,32,32,64,4],[64,128,32,32,32,4],[128,64,32,32,32,4],[128,128,32,64,32,5]],
 presetName:a=>`${a.slice(0,3).join('×')}, warp ${a[3]}×${a[4]}, ${a[5]} stages`,
 sel:{bm:{v:2,t:'bm_idx'},bn:{v:5,t:'bn_idx'},w:{v:5,t:'w (warp)'},l:{v:13,t:'l (lane)'},kt:{v:0},kk:{v:0,step:16},mi:{v:1},nj:{v:1}},
 max:d=>({bm:G/d.BM-1,bn:G/d.BN-1,w:d.NW-1,l:31,kt:d.numK-1,kk:d.BK-16,mi:d.MI-1,nj:d.NI/2-1}),
 derive(c){const{BM,BN,BK,WM,WN,STAGES}=c,WARPS_N=BN/WN,NW=BM/WM*WARPS_N,NT=NW*32,MI=WM/16,NI=WN/8,CA=BK/8,CB=BN/8;
  return{...c,WARPS_N,NW,NT,MI,NI,CA,CB,RPL:Math.max(1,8/CA),A_STAGE:BM*BK,B_STAGE:BK*BN,A_CP:BM*BK/8/NT,B_CP:BK*BN/8/NT,smem:STAGES*(BM*BK+BK*BN)*2,regs:4*MI*NI+4*MI+2*NI,numK:G/BK}},
 // static_asserts of the kernel + shared memory + a lower bound on registers (more would spill)
 ok:d=>[d.WARPS_N,d.BM/d.WM,d.A_CP,d.B_CP].every(Number.isInteger)&&d.NT<=1024&&d.NI%2==0&&d.CB>=8&&d.STAGES>=2&&d.smem<=LIM&&d.regs<=Math.min(255,65536/d.NT),
 html:`<section><h2>One block owns one tile of C</h2><div class="scroll" id="whole"></div><p class="cap">The block walks its row panel of A and column panel of B one kt tile at a time. Click C to change block.</p></section>
<section><h2>Staged pipeline</h2><div class="scroll" id="pipe"></div><p class="cap">L<i>j</i>: async copy of tile j, from issue to where it must have landed. C<i>j</i>: ldmatrix + mma on it. Red line: <code>cp_async_wait&lt;STAGES−2&gt;</code> + <code>__syncthreads</code>, so all copies are in and nobody still reads the stage about to be overwritten.</p></section>
<section><h2>Block, warps, subtiles</h2><div class="scroll" id="block"></div><p class="cap">Brown: what the selected warp reads, darker for step kk. Yellow: the pieces enlarged under “Inside the registers”. Click a warp to select it.</p></section>
<div class="col"><section><h2>Constants</h2><div id="const"></div></section>
<section><h2>Who copies what: load_tile</h2><div class="row"><div><b>As, one stage</b><div class="scroll" id="la"></div></div><div><b>Bs, one stage</b><div class="scroll" id="lb"></div></div></div><p class="cap">idx = tid + i·NT, r = idx / CA (or CB), c = idx % CA (or CB). Turquoise: selected warp. Red: selected thread, drawn taller than scale. Logical positions, before the swizzle.</p></section></div>
<section style="flex-basis:100%"><h2>Swizzle, in 128 B shared-memory lines</h2><div class="row"><div><div class="scroll" id="sa"></div><p class="cap" id="ca"></p></div><div><div class="scroll" id="sb"></div><p class="cap" id="cb"></p></div></div>
<p>Coloured cells: the 8 rows (8 FP16 each) of one 8×8 matrix, read together by 8 lanes. c<i>n</i>: logical chunk stored there. Same column = same 4 banks: on different lines, that is a conflict.</p></section>
<section><h2>Inside the registers: two mma.m16n8k16</h2><div class="scroll" id="frag"></div><p class="cap">Cell number = lane that receives the element. <b class="c-red">Red</b>: what lane l receives. <b class="c-mma">Blue outline</b>: the 8 FP16 whose address lane l supplies, inside its 8×8 matrix (light blue). l moves both; kk, mi, nj move the yellow squares and the indices on the edges. Click a cell to select its lane.</p></section>
<section class="text"><h2>One thread, start to finish</h2><ol id="trace"></ol></section>`,
 draw(d,s){const p=pos(d,s),L=document.getElementById.bind(document);whole(d,s);block(d,s);
  pipe('pipe',{S:d.STAGES,n:d.numK,cur:s.kt,ix:'kt',key:'kt',stages:'STAGES'});
  L('const').innerHTML=consts([['WARPS_N','warp','BN / WN',d.WARPS_N,'warps / block row'],['NT','warp','BM/WM · WARPS_N · 32',d.NT,'threads / block'],['MI','mma','WM / 16',d.MI,'subtiles / warp col'],['NI','mma','WN / 8',d.NI,'subtiles / warp row'],['MI·NI','mma','',d.MI*d.NI,'mma / warp / kk step'],['CA','chunk','BK / 8',d.CA,'chunks / As row'],['CB','chunk','BN / 8',d.CB,'chunks / Bs row'],['RPL','chunk','max(1, 8 / CA)',d.RPL,'As rows / 128 B line'],['A_CP','copy','BM·BK / 8 / NT',d.A_CP,'cp.async / thread / tile'],['B_CP','copy','BK·BN / 8 / NT',d.B_CP,'cp.async / thread / tile'],['A_STAGE','stage','BM · BK',d.A_STAGE,'FP16 / stage'],['B_STAGE','stage','BK · BN',d.B_STAGE,'FP16 / stage'],['numK','stage','K / BK',d.numK,'k-tiles / block'],['smem','stage','STAGES · (A_STAGE + B_STAGE) · 2 B',d.smem/1024,'KB / block (max 99)'],['acc','mma','MI · NI · 4',4*d.MI*d.NI,'FP32 / thread']]).replace('= </span>','</span>');
  loads('la',{R:d.BM,C:d.CA,n:d.A_CP,NT:d.NT,w:s.w,tid:p.tid,cw:2,rh:1/16,Rn:'BM',Cn:'CA',hs:'1 square = 4 FP16',vs:'1 square = 16 rows',label:'As chunks copied by the selected thread'});
  loads('lb',{R:d.BK,C:d.CB,n:d.B_CP,NT:d.NT,w:s.w,tid:p.tid,cw:1,rh:1/4,Rn:'BK',Cn:'CB',hs:'1 square = 8 FP16',vs:'1 square = 4 rows',label:'Bs chunks copied by the selected thread'});
  memLines('sa',{per:d.CA,r0:p.rA&~7,c:p.cA,lane0:8*p.q,sel:s.l&7,phys:(r,c)=>physA(d,r,c)});memLines('sb',{per:d.CB,r0:p.rB&~7,c:p.cB,lane0:8*p.q,sel:s.l&7,phys:physB});
  L('ca').innerHTML=tint(`<b>As</b>, logical chunk c=${p.cA}. A row is BK FP16, so RPL rows share a line. Physical chunk = <code>c ^ ((r / RPL) % CA)</code>.`,colors);
  L('cb').innerHTML=tint(`<b>Bs</b>, logical chunk c=${p.cB}. A row is BN FP16, whole lines, so every row starts at slot 0. Physical chunk = <code>c ^ (r &amp; 7)</code>.`,colors);
  frag('frag',{lane:s.l,key:'l',A:{t:`fa[mi=${s.mi}], from As`,H:'k',h0:s.kk,V:'r',v0:p.wm*d.WM+s.mi*16,addr:1},B:{t:`fb[ni=${2*s.nj}], fb[ni=${2*s.nj+1}], from Bs`,H:'n',h0:p.wn*d.WN+16*s.nj,V:'k',v0:s.kk,trans:1},C:[`acc[${s.mi}][${2*s.nj}]`,`acc[${s.mi}][${2*s.nj+1}]`],mini:{KT:d.BK/16,MI:d.MI,NN:d.NI/2,kt:s.kk/16,mi:s.mi,nn:s.nj,t:'position in the warp tile WM×WN'}});
  trace(d,s)},_test:{physA,physB,pos}});}
