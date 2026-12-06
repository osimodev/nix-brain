(function(){
'use strict';
var root=document.documentElement;
document.getElementById('theme').addEventListener('click',function(){
  var t=root.dataset.theme==='light'?'dark':'light';root.dataset.theme=t;
  try{localStorage.setItem('bb-theme',t);}catch(e){}
});
var navEl=document.querySelector('.nav'),menuBtn=document.getElementById('menu');
if(menuBtn){
  menuBtn.addEventListener('click',function(){var o=navEl.classList.toggle('open');menuBtn.setAttribute('aria-expanded',o?'true':'false');});
  document.querySelectorAll('.links a').forEach(function(a){a.addEventListener('click',function(){navEl.classList.remove('open');menuBtn.setAttribute('aria-expanded','false');});});
}
var GITHUB='https://github.com/osimodev/nix-brain';
document.querySelectorAll('[data-github]').forEach(function(a){a.href=GITHUB;});
document.querySelectorAll('[data-github-path]').forEach(function(a){a.href=GITHUB+'/'+a.dataset.githubPath;});
document.addEventListener('click',function(e){
  var b=e.target.closest('.copy');if(!b)return;
  var host=b.closest('[data-copy]')||b.parentElement.querySelector('[data-copy]');
  if(!host)return;
  var txt=host.getAttribute('data-copy');
  var done=function(){var o=b.textContent;b.textContent='Copied';setTimeout(function(){b.textContent=o;},1200);};
  if(navigator.clipboard&&navigator.clipboard.writeText){navigator.clipboard.writeText(txt).then(done,done);}else{done();}
});
document.querySelectorAll('[data-tabs]').forEach(function(box){
  box.querySelectorAll('[data-tab]').forEach(function(btn){
    btn.addEventListener('click',function(){
      box.querySelectorAll('[data-tab]').forEach(function(x){x.setAttribute('aria-selected',x===btn?'true':'false');});
      box.querySelectorAll('[data-pane]').forEach(function(p){p.hidden=p.dataset.pane!==btn.dataset.tab;});
    });
  });
});
var bars=document.querySelector('.bars');
if(bars){
  if('IntersectionObserver' in window){
    new IntersectionObserver(function(en,ob){en.forEach(function(x){if(x.isIntersecting){bars.classList.add('on');ob.disconnect();}});},{threshold:.3}).observe(bars);
  }else bars.classList.add('on');
}
var DEMOS=[
 [['c','python examples/quickstart.py'],
  ['o','stored 39 memories (embedder: Embedder)\n<span class="t-d">synthetic example · no personal data</span>'],
  ['q','What are the names of my cats?'],
  ['o','<span class="t-s">#1</span>  <span class="t-d">[meaning 0.60]</span> The user has two cats called Miso and Pickle.\n<span class="t-b">#3</span>  <span class="t-d">[topic cat]</span> Pickle the cat was adopted from a rescue shelter in March.\n<span class="t-b">#2</span>  <span class="t-d">[topic cat]</span> Miso, the grey cat, is afraid of the vacuum cleaner.'],
  ['q','Which cat is scared of the vacuum?'],
  ['o','<span class="t-s">#2</span>  <span class="t-d">[meaning 0.81]</span> Miso, the grey cat, is afraid of the vacuum cleaner.\n<span class="t-b">#1</span>  <span class="t-d">[meaning 0.58]</span> The user has two cats called Miso and Pickle.\n<span class="t-b">#3</span>  <span class="t-d">[topic cat]</span> Pickle the cat was adopted from a rescue shelter in March.']],
 [['c','python examples/quickstart.py'],
  ['o','stored 39 memories (embedder: Embedder)'],
  ['q','When is my half marathon?'],
  ['o','<span class="t-s">#4</span>  <span class="t-d">[meaning 0.71]</span> The user is training for a half marathon in April.'],
  ['q','When should the budgeting app beta launch?'],
  ['o','<span class="t-s">#12</span> <span class="t-d">[meaning 0.83]</span> The user wants to launch the budgeting app beta in June.\n<span class="t-b">#28</span> <span class="t-d">[meaning 0.61]</span> The user is saving for a new laptop and plans to buy one after the app beta ships.\n<span class="t-b">#10</span> <span class="t-d">[meaning 0.70]</span> The user is building a budgeting app in their spare time.']],
 [['c','python examples/quickstart.py'],
  ['o','stored 39 memories (embedder: Embedder)'],
  ['q','Where does my sister live?'],
  ['o','<span class="t-s">#13</span> <span class="t-d">[meaning 0.62]</span> The user\'s sister Priya lives in Lisbon and works as a nurse.\n<span class="t-b">#15</span> <span class="t-d">[topic sister]</span> Priya\'s birthday is on 9 September.\n<span class="t-b">#14</span> <span class="t-d">[topic sister]</span> The user is flying to Lisbon in May to visit Priya.'],
  ['q','Who runs the bakery?'],
  ['o','<span class="t-s">#29</span> <span class="t-d">[meaning 0.71]</span> The user\'s best friend Jonas runs a small bakery and is opening a second shop.\n<span class="t-b">#30</span> <span class="t-d">[meaning 0.65]</span> The user helped Jonas design the logo for the second bakery shop.']]
];
var body=document.getElementById('term-body'),tabs=document.querySelectorAll('[data-demo]');
var reduce=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
var token=0,cur=0,timer=null;
function sleep(ms,t){return new Promise(function(r){timer=setTimeout(function(){r(t===token);},ms);});}
function prefix(kind,txt){if(kind==='o')return txt;txt=txt.replace(/&/g,'&amp;').replace(/</g,'&lt;');if(kind==='c')return '<span class="t-p">$</span> '+txt;if(kind==='q')return '<span class="t-b">Q:</span> '+txt;return txt;}
function renderStatic(i){body.innerHTML=DEMOS[i].map(function(l){return prefix(l[0], l[0]==='o'?l[1]:l[1]);}).join('\n')+'\n<span class="t-p">$</span> ';}
async function play(i){
  var t=++token;clearTimeout(timer);cur=i;body.innerHTML='';
  if(reduce){renderStatic(i);return;}
  var html='';
  for(var k=0;k<DEMOS[i].length;k++){
    var ln=DEMOS[i][k];
    if(ln[0]==='c'||ln[0]==='q'){
      var txt=ln[1],shown='';
      for(var c=0;c<txt.length;c++){
        shown+=txt[c];
        body.innerHTML=html+prefix(ln[0],shown)+'<span class="cursor"></span>';
        if(!await sleep(16+Math.random()*22,t))return;
      }
      html+=prefix(ln[0],txt)+'\n';
      body.innerHTML=html;
      if(!await sleep(260,t))return;
    }else{
      html+=ln[1]+'\n';body.innerHTML=html;
      if(!await sleep(900,t))return;
    }
  }
  body.innerHTML=html+'<span class="t-p">$</span> <span class="cursor"></span>';
  if(!await sleep(4200,t))return;
  var n=(i+1)%DEMOS.length;select(n);
}
function select(i){tabs.forEach(function(b,j){b.setAttribute('aria-selected',j===i?'true':'false');});play(i);}
tabs.forEach(function(b){b.addEventListener('click',function(){select(+b.dataset.demo);});});
if(document.getElementById('term')){
  if('IntersectionObserver' in window){
    var started=false;
    new IntersectionObserver(function(en){en.forEach(function(x){
      if(x.isIntersecting&&!started){started=true;play(0);}
      else if(!x.isIntersecting&&started){token++;clearTimeout(timer);}
      else if(x.isIntersecting&&started){play(cur);}
    });},{threshold:.2}).observe(document.getElementById('term'));
  }else play(0);
}
})();
