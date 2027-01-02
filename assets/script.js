'use strict';

const motion=matchMedia('(prefers-reduced-motion: reduce)');
// The local film is rendered from the Panda visual meshes in robosuite.
const film=$('#panda'), action=$('#movie-action'), stageName=$('#stage-name');
const playLine=$('.play-line i');
let frame;
function drawProgress(){
  const t=film.currentTime;
  const title=t<1.31?'V0 · Attempt':t<2.4?'V0 · Slipped':t<3.3?'Reflect':t<6.38?'V1 · Retry':'V1 · Aligned';
  if(stageName.textContent!==title){
    stageName.textContent=title;
    if(!motion.matches)stageName.animate([{opacity:0,transform:'translateY(4px)'},{opacity:1,transform:'none'}],{duration:250,easing:'cubic-bezier(.22,1,.36,1)'});
  }
  playLine.style.transform='scaleX('+t/film.duration+')';
  if(!film.paused)frame=requestAnimationFrame(drawProgress);
}
function playbackState(){
  cancelAnimationFrame(frame);
  const ended=film.ended;
  action.innerHTML=icon(ended?'reset':film.paused?'play':'pause');
  action.setAttribute('aria-label',(ended?'Replay':film.paused?'Play':'Pause')+' animation');
  if(ended)stageName.textContent='Replay';
  else if(!film.paused)drawProgress();
}
film.onplay=film.onpause=film.onended=playbackState;
action.onclick=()=>film.paused?film.play():film.pause();
if(!motion.matches)film.play().catch(playbackState);
else stageName.textContent='Play animation';

const affiliations=all('.affiliations span');
for(const author of all('.authors span')){
  const numbers=author.querySelector('sup').textContent.split(',');
  author.onpointerenter=()=>affiliations.forEach(affiliation=>{
    affiliation.classList.toggle('matched',numbers.includes(affiliation.querySelector('sup').textContent));
  });
  author.onpointerleave=()=>affiliations.forEach(el=>el.classList.remove('matched'));
}

// Anchor navigation follows the section currently visible beneath the header.
const menu = $('.mobile');
function setMenu(open) {
  menu.setAttribute('aria-expanded', String(open));
  menu.innerHTML = icon(open ? 'close' : 'menu');
  $('#nav').classList.toggle('open',open);
}
menu.onclick = () => setMenu(menu.getAttribute('aria-expanded')!=='true');
document.addEventListener('click', event => { if (!event.composedPath().includes(menu) && $('#nav').classList.contains('open')) setMenu(false); });
document.addEventListener('keydown', event => { if (event.key==='Escape' && $('#nav').classList.contains('open')) {setMenu(false); menu.focus();} });
const links = all('#nav a');
function track() {
  const bottom = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight-3;
  const active = bottom ? links.at(-1) : links.filter(a => $(a.hash).getBoundingClientRect().top < 145).at(-1) || links[0];
  if (active.hasAttribute('aria-current')) return;
  links.forEach(link => link.removeAttribute('aria-current'));
  active.setAttribute('aria-current','location');
}
window.addEventListener('scroll',track,{passive:true});
window.addEventListener('resize',track);

const sketches=new IntersectionObserver(entries=>{
  for(const {target,intersectionRatio} of entries){
    if(intersectionRatio<.65)continue;
    target.classList.add('in-view');
    sketches.unobserve(target);
  }
},{threshold:.65});
all('.rq-figure').forEach(graph=>sketches.observe(graph));

all('[data-open]').forEach(b => b.onclick = () => openPanel(b.dataset.open));
all('dialog').forEach(d => {
  d.querySelector('.dismiss').onclick=()=>d.close();
  d.addEventListener('click',e=>{if(e.target===d)d.close();});
  d.addEventListener('close',()=>{
    d.querySelectorAll('video').forEach(v=>v.pause());
  });
});


// Both recordings use 20 frames per second. Let the longer one drive the clock.
const videos=all('#compare video'), seek=$('#seek'), toggle=$('#toggle');
let lead=videos[0], raf=0, generation=0, playing=false;
function setStep(n) {
  const step=Math.min(230, Math.round(n));
  seek.value=step;
  $('#elapsed').value=step+' / 230';
  seek.setAttribute('aria-valuetext','Step '+step+' of 230');
}
function stopPair() {
  playing=false;
  cancelAnimationFrame(raf);
  videos.forEach(v=>v.pause());
  toggle.innerHTML=icon('play');
  toggle.setAttribute('aria-label','Play');
}
function tick() {
  if(!playing)return;
  if(lead.ended){setStep(230); stopPair();return;}
  setStep(lead.currentTime*20);
  for(const v of videos) {
    if(v!==lead && v.readyState>1 && Math.abs(lead.currentTime-v.currentTime)>.11 && !v.seeking && !v.ended)
      v.currentTime=Math.min(lead.currentTime,v.duration);
  }
  raf=requestAnimationFrame(tick);
}
function seekBoth(step) {
  videos.forEach(v=>{if(Number.isFinite(v.duration))v.currentTime=Math.min(step/20,v.duration);});
  setStep(step);
}
function playPair() {
  if (lead.ended || Number(seek.value)>=230) seekBoth(0);
  const id=generation;
  playing=true;
  toggle.setAttribute('aria-label','Pause');
  toggle.innerHTML=icon('pause');
  videos.forEach(v=>{
    if(v.ended && v!==lead && lead.currentTime>=v.duration) return;
    v.play().catch(e=>{if(id===generation && e.name!=='AbortError')stopPair();});
  });
  cancelAnimationFrame(raf);tick();
}
toggle.onclick=()=>playing?stopPair():playPair();
$('#restart').onclick=()=>{stopPair();seekBoth(0);playPair();};
seek.addEventListener('input',()=>{stopPair();seekBoth(Number(seek.value));});
$('#seed').innerHTML=gym.traces.map(([id,,initial,,updated])=>{
  const status=initial ? (updated?'Both succeed':'Regression') : (updated?'Improved':'Both fail');
  return `<button data-key="${id}" aria-pressed="${id===1}">${status}<small>${id<10?'Dev':'Test'} · ${id}</small></button>`;
}).join('');

function loadScene(key){
  generation++;
  stopPair();setStep(0);
  const [,s0,ok0,s1,ok1,caption]=gym.traces.find(row=>row[0]===Number(key));
  lead=videos[s1>s0?1:0];
  videos.forEach((v,i)=>{
    v.muted=true;
    v.src='assets/compare/'+key+'-'+i+'.mp4';v.load();
    const ok=i?ok1:ok0;
    v.nextElementSibling.innerHTML=`<span class="${ok?'pos':'neg'}">${ok?'Success':'Failed'}</span> <small>${i?s1:s0} steps</small>`;
  });
  $('#trace').textContent=caption;
}
loadScene('1');
choices('seed',key=>{loadScene(key); playPair();});
document.addEventListener('visibilitychange',()=>{if(document.hidden)stopPair();});

// Outcomes are grouped by change, not ordered by scene ID.
const strip=$('.outcome-strip');
strip.innerHTML='<i></i>'.repeat(15);

// Only the first visit starts playback. Scrolling back never resets a chosen scene.
let firstView=true;
const observer=new IntersectionObserver(entries=>{
  for(const entry of entries){
    if(entry.target.id==='compare'){
      if(!entry.isIntersecting){stopPair();continue;}
      if(firstView && entry.intersectionRatio>=.45){
        if(!motion.matches && !playing && Number(seek.value)===0)playPair();
        firstView=false;
      }
    }else if(entry.intersectionRatio>=.45){
      observer.unobserve(entry.target);
      if(motion.matches)continue;
      if(entry.target===strip){
        strip.classList.add('shown');
        continue;
      }
      const numbers=all('.scope dd'), ends=numbers.map(el=>+el.textContent);
      const start=performance.now();
      function count(now){
        const t=Math.min(Math.max(now-start,0)/800,1);
        numbers.forEach((el,i)=>el.textContent=Math.round(ends[i]*(1-(1-t)**3)));
        if(t<1)requestAnimationFrame(count);
      }
      requestAnimationFrame(count);
    }
  }
},{threshold:[0,.45]});
observer.observe($('.scope'));
observer.observe(strip);
observer.observe($('#compare'));
track();
