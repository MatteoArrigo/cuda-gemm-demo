// lib.js: drawing toolkit shared by every kernel page. No DOM access at load time, so test.js can run it in Node.
// All coordinates are in grid squares; q = pixels per square. Matrices start at integer x, y, so their edges fall on the grid.
const KV={pages:[],register(p){this.pages.push(p)}};
(()=>{
const seq=n=>Array.from({length:Math.max(0,n)},(_,i)=>i);
const fill=(a,o=1)=>`fill="var(--${a})" fill-opacity="${o}"`;
const line=(a,w=1.5,d='')=>`fill="none" stroke="var(--${a})" stroke-width="${w}"${d?` stroke-dasharray="${d}"`:''}`;
const mid='text-anchor="middle"',end='text-anchor="end"';
const ink=(a,x='')=>`style="fill:var(--${a});font-weight:700;${x}"`,bold='style="font-weight:700"',sm='style="font-size:11px"';
// Inner divisions of a matrix: faint and dashed, the squared paper stays visible under them.
const faint=(a,w=1)=>line(a,w,'3 3')+' stroke-opacity=".5"';
const kit=q=>{const k={
 // Visible edges of the n sheets behind a w x h matrix, one square apart; up: towards the top right instead of the bottom right
 stack:(x,y,w,h,n,up)=>seq(n).map(i=>`<path d="${up?`M${(x+i+1)*q} ${(y-i)*q}v${-q}h${w*q}v${h*q}h${-q}`:`M${(x+w+i)*q} ${(y+i+1)*q}h${q}v${h*q}h${-w*q}v${-q}`}" ${line('stage')}/>`).join(''),
 r:(x,y,w,h,a,e='')=>`<rect x="${x*q}" y="${y*q}" width="${w*q}" height="${h*q}" ${a} ${e}/>`,
 l:(a,b,x,y,s)=>`<line x1="${a*q}" y1="${b*q}" x2="${x*q}" y2="${y*q}" ${s}/>`,
 t:(x,y,s,a='',e='')=>`<text x="${x*q}" y="${y*q}" ${a} ${e}>${s}</text>`,
 // dimension lines, named after the constant in the code
 dh:(a,b,y,s,c='ink')=>k.l(a,y,b,y,line(c,1.2))+k.l(a,y-.25,a,y+.25,line(c,1.2))+k.l(b,y-.25,b,y+.25,line(c,1.2))+k.t((a+b)/2,y-.3,s,mid,ink(c)),
 dv:(a,b,x,s,c='ink',right=0)=>k.l(x,a,x,b,line(c,1.2))+k.l(x-.25,a,x+.25,a,line(c,1.2))+k.l(x-.25,b,x+.25,b,line(c,1.2))+k.t(x+(right?.35:-.35),(a+b)/2+4/q,s,right?'':end,ink(c))};return k};
// Figure on squared paper. hs / vs: what hb squares across / vb squares down are worth.
const fig=(id,q,W,H,hs,vs,body,label,hb=1,vb=1)=>{
 const bh=Math.max(vb*q,15)+8,v0=Math.ceil((3+bh/2-vb*q/2)/q)*q,cy=v0+vb*q/2,top=Math.ceil((cy+bh/2+2)/q),x2=Math.ceil((q+hb*q+hs.length*6.7+30)/q)*q,bw=x2+vs.length*6.7+18-q*.5,w=Math.max(W*q,Math.ceil((bw+q)/q)*q),h=(H+top)*q;
 const T=(x,s)=>`<text x="${x}" y="${cy+4.5}" style="font-weight:700;font-size:12.5px">${s}</text>`;
 document.getElementById(id).innerHTML=`<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img" aria-label="${label}"><defs><pattern id="g-${id}" width="${q}" height="${q}" patternUnits="userSpaceOnUse"><path d="M${q} 0H0V${q}" fill="none" stroke="var(--grid)"/></pattern></defs><rect width="${w}" height="${h}" fill="url(#g-${id})"/>
 <rect x="${q*.5}" y="${cy-bh/2}" width="${bw}" height="${bh}" fill="var(--mark)" stroke="var(--ink)" stroke-width="1.5"/>
 <path d="M${q} ${cy}h${hb*q}M${q} ${cy-5}v10M${q+hb*q} ${cy-5}v10M${x2} ${v0}v${vb*q}M${x2-5} ${v0}h10M${x2-5} ${v0+vb*q}h10" stroke="var(--ink)" stroke-width="2.2" fill="none"/>${T(q+hb*q+7,hs)}${T(x2+10,vs)}
 <g transform="translate(0 ${top*q})">${body}</g></svg>`};

// ---- Tensor Core index maps (checked against an ldmatrix / mma simulation in test.js) ----
// Lane holding element (r, k) of an m16k16 A fragment, or (r, n) of two adjacent m16n8 accumulators.
const laneA=(r,k)=>(r%8)*4+(k%8>>1);
// Lane holding element (k, n) of two adjacent n8 B fragments.
const laneB=(k,n)=>(n%8)*4+(k%8>>1);
// Which 8 elements does lane l address? A and transposed B: 8 along a row.
const addrRow=l=>({row:(l&7)+8*((l>>3)&1),col:8*(l>>4)});
// Plain (non-transposed) B, e.g. K stored [key][d]: key row, d chunk.
const addrKey=l=>({key:(l&7)+8*(l>>4),d:8*((l>>3)&1)});

// Who issues which cp.async: idx = tid + i*NT over the chunks of a tile with R rows of C chunks.
const loads=(id,o)=>{const q=13,k=kit(q),{R,C,n,NT,w,tid,cw,rh}=o,x=4,y=2,H=R*rh;let b=k.r(x,y,C*cw,H,fill('card',.45)),last=-9;
 for(const i of seq(n))b+=k.r(x,y+Math.floor((w*32+i*NT)/C)*rh,C*cw,32/C*rh,fill('load',.85));
 for(const i of seq(C-1))b+=k.l(x+(i+1)*cw,y,x+(i+1)*cw,y+H,line('chunk',.8));
 for(const i of seq(n)){const v=tid+i*NT,r=Math.floor(v/C),c=v%C,Y=y+r*rh,h=Math.max(rh,.3);b+=k.r(x+c*cw,Y+rh/2-h/2,cw,h,fill('red'));
  if(Y-last>.95){last=Y;b+=k.t(x+C*cw+.4,Y+.4,`i=${i}: r=${r}, c=${c}`,'',ink('red','font-size:11px'))}}
 b+=k.r(x,y,C*cw,H,line('ink',2))+k.dh(x,x+C*cw,y-.6,o.Cn,'chunk')+k.dv(y,y+H,x-.6,o.Rn);
 fig(id,q,x+C*cw+9,y+H+.6,o.hs,o.vs,b,o.label)};

// One tile laid out exactly as in shared memory: every drawn row is one 128 B line (8 slots of 16 B).
// phys(r, c) = physical chunk of logical chunk c in tile row r; it is an XOR, so it is its own inverse.
const memLines=(id,o)=>{const q=14,k=kit(q),{per,r0,c,lane0,sel,phys}=o,n=8*per/8,y=3;let b='',res=[];
 for(const z of[0,1]){const x=7+z*18,cnt=Array(8).fill(0),P=(r,v)=>z?phys(r,v):v;for(const i of seq(8))cnt[(i*per+P(r0+i,c))%8]++;res.push(Math.max(...cnt));
  for(const p of seq(8*per)){const i=Math.floor(p/per),r=r0+i,log=P(r,p%per),X=x+(p%8)*2,Y=y+Math.floor(p/8),hit=log==c;
   b+=k.r(X,Y,2,1,hit?fill(cnt[p%8]>1?'red':'warp',i==sel?1:.68):fill('card',.8))+k.t(X+1,Y+.8,hit?'l='+(lane0+i):'c'+log,mid,`style="font-size:11px;fill:${hit?'#fff':'#8a7d77'};${hit?'font-weight:700':''}"`)}
  for(const i of seq(9))b+=k.l(x+2*i,y,x+2*i,y+n,line('chunk',.7));
  for(const i of seq(n+1))b+=k.l(x,y+i,x+16,y+i,line('soft',.5));
  if(per<8)for(const i of seq(8/per))if(i)b+=k.l(x+i*per*2,y,x+i*per*2,y+n,line('ink',2.5));          // several rows per line
  else;if(per>8)for(const i of seq(8))b+=k.l(x,y+i*per/8,x+16,y+i*per/8,line('ink',2));                 // several lines per row
  b+=k.r(x,y,16,n,line('ink',2))+seq(8).map(i=>k.t(x+2*i+1,y-.25,i,mid,sm)).join('')+k.t(x+8,y-1.3,z?'with swizzle':'without swizzle',mid,bold)
   +k.t(x+8,y+n+1.1,res[z]==1?'8 different slots: no conflict':`${res[z]} lanes per slot: ${res[z]}-way conflict`,mid,ink(res[z]==1?'warp':'red'))}
 b+=k.t(6.7,y-.25,'slot',end,sm);
 for(const i of seq(n)){const a=r0+Math.floor(i*8/per);if(per<=8||i%(per/8)==0)b+=k.t(6.7,y+i+.8,per<8?`r=${a}–${a+8/per-1}`:'r='+a,end,sm)}
 fig(id,q,42,y+n+1.8,'1 square = 4 FP16 = 8 B  (slot = 16 B)','1 square = one 128 B line',b,'Tile rows laid out in 128-byte shared-memory lines',1,1);return res};

// Multistage ring. Tile j lives in slot j % S, is issued in iteration j-S+1 and must have landed at the wait of iteration j.
const pipe=(id,o)=>{const q=14,k=kit(q),{S,n,cur,ix,stages}=o,N=Math.min(6,n),T=7,x0=9,y=2+(o.reg?2:0),RH=2,a=Math.max(0,Math.min(cur-2,n-N)),xe=x0+T*(N+1),X=j=>x0+T*(j-a+1),Y=j=>y+(j%S)*RH,by=y+S*RH;let b='';
 b+=k.r(X(cur),0,T,by+4,fill('mark',.45));
 for(const i of seq(S))b+=k.t(x0-.4,y+i*RH+1.3,'stage '+i,end,ink('stage'))+k.r(x0,y+i*RH,T*(N+1),RH,line('ink',1));
 for(let j=Math.max(0,a-1);j<Math.min(n,a+N+S);j++){let u=j<S-1?(a?-9:x0+.4+(o.reg?1.2:0)+j*(T-1)/(S-1)):X(j-S+1)+.4,v=X(j)-.1;const cut=u<x0;u=Math.max(u,x0);v=Math.min(v,xe);
  if(v>u)b+=k.r(u,Y(j)+.3,v-u,1.4,fill('load')+' stroke="var(--ink)"')+k.t(u+.3,Y(j)+1.35,(cut?'… ':'')+'L'+j,'',bold);
  if(j>=a&&j<a+N)b+=k.r(X(j)+.3,Y(j)+.3,T-.4,1.4,fill('calc')+' stroke="var(--ink)"')+k.t(X(j)+T/2,Y(j)+1.35,'C'+j,mid,bold)}
 if(o.reg)b+=o.reg(k,x0,y-2,T,xe,a);
 b+=k.t(x0+T/2,.9,a?'… earlier':'prologue',mid,bold);
 for(const i of seq(N)){const j=a+i,x=X(j),lo=j+1,hi=Math.min(n-1,j+S-2),nx=j+S-1;b+=k.l(x,.2,x,by+.2,line('red',2.2,'5 3'))+k.t(x+T/2,.9,`${ix}=${j}`,mid,bold)
  +k.t(x+.3,by+1.1,'L'+j)+k.t(x+.3,by+2.2,hi<lo?'none':hi==lo?'L'+lo:`L${lo}–L${hi}`)+k.t(x+.3,by+3.3,nx<n?`L${nx} → stage ${nx%S}`:'empty commit')
  +k.r(x,0,T,by+4,'fill="transparent"',`data-set="${o.key}:${j}"`)}
 b+=k.t(x0-.4,by+1.1,'has landed',end,ink('red'))+k.t(x0-.4,by+2.2,'may be in flight',end)+k.t(x0-.4,by+3.3,'then issue',end);
 fig(id,q,xe+.5,by+4,`= 1 iteration of ${ix} (order only, not durations)`,`= 1 of ${stages} stages`,b,'Staged pipeline',T,RH)};

// Register fragments of one ldmatrix.x4 pair + two adjacent mma.m16n8k16. Red = received by lane l, blue = addressed by lane l.
const frag=(id,o)=>{const q=o.q||17,k=kit(q),l=o.lane,xA=4,xC=24,yB=2,yC=21;let b='';
 const mat=(x,y,ln,reg,c,H,V)=>{b+=k.r(x,y,16,16,fill('card'));
  for(const r of seq(16))for(const j of seq(16)){const v=ln(r,j),on=v==l;b+=(on?k.r(x+j,y+r,1,1,fill('red')):'')+k.t(x+j+.5,y+r+.73,on?reg(r,j):v,mid,on?'style="fill:#fff;font-weight:700;font-size:11px"':'style="fill:var(--soft);font-size:11px"')+k.r(x+j,y+r,1,1,'fill="transparent"',`data-set="${o.key}:${v}"`)}
  b+=k.l(x+8,y,x+8,y+16,line(c,H))+k.l(x,y+8,x+16,y+8,line(c,V,V<2?'5 4':''))+k.r(x,y,16,16,line('ink',2.2))};
 mat(xA,yC,laneA,(r,j)=>'a'+((r>7)+2*(j>7)),'mma',1.4,1.4);mat(xC,yB,laneB,(r)=>'b'+(r>7?1:0),'mma',2.5,1.4);mat(xC,yC,laneA,(r,j)=>'c'+(2*(r>7)+j%2),'mma',2.5,1.4);
 const box=(x,y,w,h,Q)=>{b+=k.r(Q[0],Q[1],8,8,fill('mma',.13),'pointer-events="none"')+k.r(x,y,w,h,line('mma',3.5),'pointer-events="none"')};
 const a=addrRow(l);if(o.A.addr)box(xA+a.col,yC+a.row,8,1,[xA+a.col,yC+(a.row&8)]);
 if(o.B.trans)box(xC+a.col,yB+a.row,8,1,[xC+a.col,yB+(a.row&8)]);else{const e=addrKey(l);box(xC+e.key,yB+e.d,1,8,[xC+(e.key&8),yB+e.d])}
 const lab=(x,y,t,H,h0,V,v0)=>{b+=(t?k.t(x+8,y-1.05,t,mid,bold):'')+k.t(x,y-.25,`${H}=${h0}`,'',sm)+k.t(x+16,y-.25,h0+15,end,sm)+k.t(x-.2,y+.75,`${V}=${v0}`,end,sm)+k.t(x-.2,y+15.75,v0+15,end,sm)};
 lab(xA,yC,o.A.t,o.A.H,o.A.h0,o.A.V,o.A.v0);lab(xC,yB,o.B.t,o.B.H,o.B.h0,o.B.V,o.B.v0);
 b+=k.t(xC+4,yC-.3,o.C[0],mid,bold)+k.t(xC+12,yC-.3,o.C[1],mid,bold);
 // locator: where these 16x16 pieces sit inside the warp's tiles; 1 square = 16 elements
 const{KT,MI,NN,kt,mi,nn}=o.mini,mx=xA+2,my=3,cx=mx+KT+1,cy=my+KT+1;b+=k.r(mx-1,my-2,Math.max(KT+NN+3,13),KT+MI+4,fill('bg')+' stroke="var(--soft)"')+k.r(mx-.8,my-1.8,10.6,1.2,fill('mark'))+k.t(mx-.5,my-.9,'here 1 square = 16 elements','',bold);
 const cells=(x,y,w,h,i,j)=>{b+=k.r(x,y,w,h,fill('card'))+k.r(x+i,y+j,1,1,fill('mark'))+seq(w-1).map(z=>k.l(x+z+1,y,x+z+1,y+h,line('mma',.7))).join('')+seq(h-1).map(z=>k.l(x,y+z+1,x+w,y+z+1,line('mma',.7))).join('')+k.r(x,y,w,h,line('ink',1.6))};
 cells(mx,cy,KT,MI,kt,mi);cells(cx,my,NN,KT,nn,kt);cells(cx,cy,NN,MI,nn,mi);b+=k.t(mx,cy+MI+.8,o.mini.t,'',sm);
 fig(id,q,xC+16.5,yC+16.6,'1 square = 1 element (A, B: FP16, C: FP32)','1 square = 1 element',b,'Register fragments by lane')};

// Constants table: [name, colour, formula, value, unit]
const consts=rows=>`<div class="const">${rows.map(([n,c,f,v,u])=>`<b class="n c-${c}" style="text-align:left">${n}</b><span class="f">= ${f}</span><span class="n c-${c}">${v}</span><span class="u">${u}</span>`).join('')}</div>`;
// Colour every constant named in a caption: "MI" -> <b class="c-mma">MI</b>
const tint=(html,names)=>html.replace(/(<[^>]*>)|\b([A-Za-z][A-Za-z_]*)\b/g,(m,tag,w)=>!tag&&Object.hasOwn(names,w)?`<b class="c-${names[w]}">${w}</b>`:m);
const list=(n,h,max=4)=>seq(Math.min(n,max)).map(h).join('<br>')+(n>max?`<br>… up to i=${n-1}`:'');
Object.assign(KV,{seq,fill,line,faint,mid,end,ink,bold,sm,kit,fig,laneA,laneB,addrRow,addrKey,loads,memLines,pipe,frag,consts,tint,list});
})();
