// app.js: tabs, parameter buttons, sliders, saved state. A page object is described in README.md.
{const $=i=>document.getElementById(i),mem={};let pg,c,s;
const valid=p=>p._v??=Object.keys(p.params).reduce((a,k)=>a.flatMap(o=>p.params[k].map(v=>({...o,[k]:v}))),[{}]).filter(o=>p.ok(p.derive(o)));
const names=()=>Object.keys(pg.params),same=(a,b)=>names().every(k=>a[k]===b[k]);
const near=(k,v)=>{let best,bd=1e9;for(const x of valid(pg))if(x[k]===v){const d=names().reduce((t,n)=>t+(n==k?0:Math.abs(Math.log2((+x[n]||1)/(+c[n]||1)))),0);if(d<bd)bd=d,best=x}return best};
const txt=(k,v)=>pg.show?.(k,v)??v;
const say=(t,hot)=>{$('msg').textContent=t||'Dashed border: allowed, but other parameters change to stay valid.';$('msg').className=hot?'hot':''};
function draw(){const d=pg.derive(c);
 // a limit may depend on another selection (causal: tiles visited depend on the query block)
 for(const i in s){const m=pg.max(d,s)[i],st=pg.sel[i].step||1;s[i]=Math.max(0,Math.min(s[i],m));s[i]-=s[i]%st;const e=$('r-'+i);e.max=m;e.value=s[i];e.disabled=!m;$('o-'+i).textContent=s[i]}
 for(const b of $('cfg').querySelectorAll('button')){const k=b.dataset.p,v=pg.params[k][b.dataset.i];b.setAttribute('aria-pressed',c[k]===v);b.classList.toggle('adj',!pg.ok(pg.derive({...c,[k]:v})))}
 if(pg.presets)$('preset').value=pg.presets.findIndex(a=>names().every((k,i)=>a[i]===c[k]));
 pg.draw(d,s);mem[pg.id]={c,s};try{localStorage.setItem('kv-'+pg.id,JSON.stringify({c,s}))}catch{}}
function restore(o){if(!o?.c)return;const x=valid(pg).find(v=>same(v,o.c));if(x){c={...x};for(const i in s)if(Number.isInteger(o.s?.[i]))s[i]=o.s[i]}}
function open(id){pg=KV.pages.find(p=>p.id==id)||KV.pages[0];c={...pg.defaults};s=Object.fromEntries(Object.entries(pg.sel).map(([k,v])=>[k,v.v]));
 let o=mem[pg.id];if(!o)try{o=JSON.parse(localStorage.getItem('kv-'+pg.id))}catch{}restore(o);
 $('tabs').innerHTML=KV.pages.map(p=>`<a href="#${p.id}" ${p==pg?'aria-current="page"':''}>${p.tab}</a>`).join('');
 $('title').textContent=pg.title;$('intro').innerHTML=KV.tint(pg.intro,pg.colors);$('sheet').innerHTML=KV.tint(pg.html,pg.colors);
 $('cfg').innerHTML=names().map(k=>`<fieldset><legend class="c-${pg.colors[k]||''}">${k}</legend>${pg.params[k].map((v,i)=>`<button type="button" id="b-${k}-${i}" data-p="${k}" data-i="${i}">${txt(k,v)}</button>`).join('')}</fieldset>`).join('')
  +(pg.presets?`<label for="preset">Tried in the repo<select id="preset"><option value="-1">other combination</option>${pg.presets.map((a,i)=>`<option value="${i}">${pg.presetName(a)}${i?'':' (default)'}</option>`).join('')}</select></label>`:'');
 if(pg.presets)$('preset').onchange=e=>{const a=pg.presets[e.target.value];if(a)c=Object.fromEntries(names().map((k,i)=>[k,a[i]]));say();draw()};
 $('ranges').innerHTML=Object.entries(pg.sel).map(([k,v])=>`<label for="r-${k}">${v.t||k} = <b id="o-${k}"></b><input type="range" id="r-${k}" min="0" step="${v.step||1}"></label>`).join('');say();draw()}
$('cfg').onclick=e=>{const b=e.target.closest('button');if(!b)return;const k=b.dataset.p,n=near(k,pg.params[k][b.dataset.i]);if(!n)return;
 const ch=names().filter(x=>x!=k&&n[x]!==c[x]).map(x=>`${x} ${txt(x,c[x])} → ${txt(x,n[x])}`);c={...n};say(ch.length?'To stay valid, also changed: '+ch.join(', '):'',ch.length);draw()};
$('ranges').oninput=e=>{s[e.target.id.slice(2)]=+e.target.value;draw()};
// any drawn element with data-set="name:value" (or "a:1,b:2") selects that value
$('sheet').onclick=e=>{const v=e.target.closest('[data-set]')?.dataset.set;if(v){for(const p of v.split(',')){const[k,n]=p.split(':');s[k]=+n}draw()}};
const go=()=>open(location.hash.slice(1));addEventListener('hashchange',go);go();
KV.debug={open,valid,set:(a,b)=>{c=a;Object.assign(s,b);draw()},near:(a,k,v)=>{c=a;return near(k,v)}};
const hot=window.claude?.hot;hot?.snapshot?.(()=>({id:pg.id,mem}));hot?.ready?.(o=>{if(o?.mem){Object.assign(mem,o.mem);open(o.id)}});}
