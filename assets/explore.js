'use strict';
(()=>{
const methods=[
 ['ASPIRE','CaP','Code as policy','Programs and skills','Executable program'],
 ['HarnessPAI','CaP','Code as policy','Code and skill memory','Code package'],
 ['EmbodiedEvo','AaP','Agent as policy','Skills and lessons','Skills and lessons'],
 ['RPent','AaP','Agent as policy','Persistent memory','Strategy memory'],
 ['ReWeave','AaP','Agent as policy','Context and workflows','Harness bundle'],
 ['Zetta','AaP + MaP','Agent and model as policy','Critics and recovery skills','Critic and recovery bundle'],
 ['ESI','AaP + MaP','Agent and model as policy','Vision-language-action parameters','Policy checkpoint']
];
// Icon strips in the 4659 × 2795 paper overview, in reading order.
const services=[
 ['Robot interaction','MuJoCo and Isaac Sim',1549,904,325],
 ['Perception','SAM 3',1930,904,262],
 ['LLM access','OpenAI, Anthropic and DeepSeek',2289,904,264],
 ['Scheduling','',2650,904,238],
 ['Sandbox','Harbor',1590,1095,238],
 ['Grasping','',1943,1095,238],
 ['Policy inference','π0.5 and VPP2',2285,1095,264],
 ['Budget tracking','',2650,1095,238],
 ['IK solver','',1590,1288,238],
 ['Motion planning','cuRobo',1931,1288,266],
 ['Model training','RLinf and OpenPI',2273,1288,290],
 ['Evaluation','',2650,1288,238]
];
$('#explore-root').innerHTML=`
<section class="section wrap" id="framework" aria-labelledby="framework-title">
  <div class="section-heading">
    <div><p class="kicker">07 / Inside the Gym</p><h2 id="framework-title">Seven methods, one testbed</h2></div>
    <p>Each method keeps its own workflow. Select a method to see which parts of the agent it changes, what the gym saves and which benchmarks it ran on.</p>
  </div>
  <div class="lab-map">
    <div class="lab-index">
      <h3>RSI methods</h3>
      <div role="group" aria-label="Inspect method" id="lab-methods">
        ${methods.map(([name,mode],i)=>`<button data-key="${i}" aria-pressed="${i===0}"><img src="assets/logo/${name}.png" alt="" width="20" height="20">${name}<small>${mode}</small></button>`).join('')}
      </div>
    </div>
    <div class="lab-core">
      <img class="lab-title" src="assets/wordmark.png" width="2160" height="1080" alt="Physical RSI Gym">
      <div id="lab-snapshot" aria-live="polite"></div>
      <h3>12 reusable services</h3>
      <ul>${services.map(([name,backend,x,y,width],i)=>`<li style="--order:${i}">
        <svg class="lab-logo" style="width:${width/3}px" viewBox="${x} ${y} ${width} 94" role="img" aria-label="${backend||name}">
          <image href="assets/overview.png" width="4659" height="2795"/>
        </svg>
        ${name}
      </li>`).join('')}</ul>
    </div>
    <div class="lab-scenes">
      <h3>Benchmarks</h3>
      <div class="lab-bench"><img loading="lazy" src="assets/video/cabinet.jpg" alt=""><div>LIBERO-PRO<small></small></div></div>
      <div class="lab-bench"><img loading="lazy" src="assets/video/tower.jpg" alt=""><div>RoboDojo<small></small></div></div>
      <div class="lab-extra"><img loading="lazy" src="assets/robosuite.jpg" alt="Two Panda arms above the handles of a container in robosuite’s TwoArmLift task."><div>robosuite</div></div>
    </div>
  </div>
  <div class="lab-links">
   <button class="quiet" data-open="lab-overview">${icon('expand')} Paper overview</button>
   <button class="quiet" data-open="diagram">${icon('expand')} System architecture</button>
  </div>
</section>
<section class="section soft" id="explore" aria-labelledby="explore-title">
 <div class="wrap">
  <p class="kicker">08 / Explore</p><h2 id="explore-title">Experiments and data</h2>
  <div class="lab-links lab-shortcuts">
    <a href="#case-study">Case study</a><a href="#demos">Videos</a><a href="#evaluation">Task pairs</a><a href="#results">Results</a><a href="#citation">BibTeX</a>
  </div>
  <section id="case-study" class="lab-block" aria-labelledby="case-title">
    <div class="case-copy">
      <p class="kicker">Case study · ReWeave</p>
      <h3 id="case-title">One update, four scenes</h3>
      <p>ReWeave changed how it places a bowl. The new version checks its grip and centers the bowl over the plate before release.</p>
      <p>The update fixed six failures on 15 unseen scenes, but introduced a new failure on scene 29. Select a scene to compare both versions at the same simulation step.</p>
    </div>
      <div id="compare">
        <div class="line"><strong>Bowl placement</strong><small>ReWeave · LIBERO-PRO</small></div>
        <p class="objective">The goal is to move the black bowl next to the ramekin onto the plate.</p>
        <div class="duo">
         <figure><figcaption>Initial <span>V0</span></figcaption><video muted playsinline preload="auto" aria-label="Initial version"></video><div class="score"></div></figure>
         <figure><figcaption>After one update <span>V1</span></figcaption><video muted playsinline preload="auto" aria-label="Updated version"></video><div class="score"></div></figure>
        </div>
        <div class="transport">
         <button class="icon" id="toggle" aria-label="Play"><svg><use href="#play"/></svg></button>
         <input aria-label="Simulation step" id="seek" type="range" min="0" max="230" value="0">
         <output for="seek" id="elapsed">0 / 230</output>
         <button class="icon" id="restart" aria-label="Replay from start"><svg><use href="#reset"/></svg></button>
        </div>
        <div id="seed" class="switch" role="group" aria-label="Select a scene from this experiment"></div>
        <p id="trace" aria-live="polite"></p>
        <figure class="outcomes">
          <figcaption>15 held-out scenes <strong>8 → 13 successes</strong></figcaption>
          <div class="outcome-strip" aria-hidden="true"></div>
          <div class="outcome-key"><span>6 newly solved</span><span>1 new failure</span><span>8 unchanged</span></div>
        </figure>
      </div>
  </section>
  <section id="demos" class="lab-block">
    <div class="line">
      <h3>Task demonstrations</h3>
      <div class="switch" id="video-filters" role="group" aria-label="Choose demonstrations">
        <button aria-pressed="true" data-key="featured">Featured</button>
        <button aria-pressed="false" data-key="libero">LIBERO-PRO</button>
        <button aria-pressed="false" data-key="dojo">RoboDojo</button>
      </div>
    </div>
    <div class="reel" aria-live="polite" id="clips"></div>
    <p class="gallery-note">These clips show example simulations. <a href="#case-study">Compare two versions on the same task</a>.</p>
  </section>
  <section id="evaluation" class="lab-block">
   <h3>Task pairs</h3>
   <div class="protocol">
    <div class="pair-browser">
     <div class="pair-head"><b>Seven pairs</b><span>Both directions</span></div>
     <div id="pairs" role="group" aria-label="Explore task pairs"></div>
    </div>
    <div class="pair-details" id="pair-detail">
     <div class="line pair-toolbar">
      <span id="pair-meta"></span>
      <button class="quiet" id="swap-pair" type="button">
       <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M2 6h16l-4-4M18 14H2l4 4"/></svg>
       Reverse task order
      </button>
     </div>
     <div class="pair-frames" aria-live="polite" aria-atomic="true"></div>
     <p id="pair-description"></p>
    </div>
   </div>
  </section>
  <section id="results" class="lab-block">
    <h3>Benchmark results</h3>
    <div class="line result-controls">
      <div class="switch" id="setting" role="group" aria-label="Evaluation type">
        <button aria-pressed="true" data-key="single">Single task</button>
        <button aria-pressed="false" data-key="transfer">Cross-task transfer</button>
      </div>
      <div class="switch" id="bench" role="group" aria-label="Results benchmark">
        <button aria-pressed="true" data-key="libero">LIBERO-PRO</button>
        <button aria-pressed="false" data-key="dojo">RoboDojo</button>
      </div>
    </div>
    <div id="results-table" role="region" aria-label="Benchmark results table" tabindex="0"></div>
    <div class="table-note">
      <p id="caption" aria-live="polite"></p>
      <button id="export" class="quiet">${icon('save')} Download CSV</button>
    </div>
    <details class="legend"><summary>How to read the metrics</summary><div id="metrics"></div></details>
  </section>
 </div>
</section>
<section id="citation" class="section wrap">
  <div class="line">
    <h2>Cite this work</h2>
    <button id="copy-bib" class="quiet" aria-live="polite"><svg viewBox="0 0 24 24"><rect x="8" y="8" width="13" height="13" rx="2"/><path d="M16 5V4a1 1 0 0 0-1-1H4a1 1 0 0 0-1 1v11a1 1 0 0 0 1 1h1"/></svg>Copy BibTeX</button>
  </div>
  <pre id="lab-bib">@misc{yang2026physicalrsi,
  title  = {{Physical RSI Gym}: An Evaluation Framework for Physical Recursive-Self-Improvement},
  author = {Fan Yang and Junsong Wu and Yihui Cai and Chenyang Fu and Ruiyuan Zhang and
            Xianyang Liu and Ge Yan and Qian Feng and Xinyang Han and Jiankai Sun and
            Guanchu Wang and Boyi Li and Tianyu Shi and Zhenya Lin and Guang Chen and
            Weinan Zhang and Xia Hu and Jun Wang and Shangding Gu},
  year   = {2026},
  eprint = {2612.50975},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url    = {https://arxiv.org/abs/2612.50975}
}</pre>
  <div class="lab-links">
    <a class="quiet" href="https://arxiv.org/abs/2612.50975">arXiv ↗</a>
    <a class="quiet" href="https://github.com/SAIL-Research-Lab/RSI-Gym">GitHub ↗</a>
  </div>
</section>
<footer><div class="wrap line"><a class="brand" href="#overview"><img width="34" height="33" src="assets/mark.svg" alt="">Physical RSI Gym</a><a href="#overview">Back to top ↑</a></div></footer>
${[['diagram','System architecture','system'],['lab-overview','Paper overview','overview']].map(([id,name,file])=>`
<dialog id="${id}" aria-label="${name}" class="lab-diagram">
 <div class="dialog-inner">
  <button class="icon dismiss" aria-label="Close">${icon('close')}</button>
  <a href="assets/${file}.png" class="quiet" download>${icon('save')} Download figure</a>
  <div class="full-figure"><img src="assets/${file}.png" alt="${name}" loading="lazy"></div>
 </div>
</dialog>`).join('')}
<dialog id="pair-preview" aria-labelledby="pair-title">
 <div class="dialog-inner">
  <button class="icon dismiss" aria-label="Close">${icon('close')}</button>
  <p class="kicker" id="pair-source"></p>
  <h2 id="pair-title"></h2>
  <img alt="">
 </div>
</dialog>
<dialog id="player" aria-labelledby="movie-name">
 <div class="dialog-inner">
  <button class="icon dismiss" aria-label="Close">${icon('close')}</button>
  <p id="movie-bench" class="kicker"></p><h2 id="movie-name"></h2>
  <video controls playsinline muted preload="none" id="movie"></video>
 </div>
</dialog>`;

function inspectMethod(index){
  const [method,,mode,targets,snapshot]=methods[index];
  $('#lab-snapshot').innerHTML=`<strong>${method} · ${mode}</strong><dl>
   <dt>Updates</dt><dd>${targets}</dd>
   <dt>Saves</dt><dd>${snapshot}</dd>
  </dl>`;
  const benches=all('.lab-bench');
  [gym.results.libero,gym.results.dojo].forEach((rows,i)=>{
    const present=rows.some(([m])=>m===method);
    benches[i].classList.toggle('unused',!present);
    benches[i].querySelector('small').textContent=present?(method==='ESI'?'Single task only':'Single task + transfer'):'Not evaluated';
  });
}
choices('lab-methods',inspectMethod);
inspectMethod(0);
const reveal=new IntersectionObserver(entries=>{
  for(const item of entries)if(item.isIntersecting){
    item.target.classList.add('shown');
    reveal.unobserve(item.target);
  }
},{threshold:.15});
all('.lab-map > div, .lab-core ul').forEach(el=>reveal.observe(el));

$('#copy-bib').onclick=async event=>{
  const button=event.currentTarget;
  const bib=$('#lab-bib'),initial=button.innerHTML;
  button.disabled=true;
  try{
    await navigator.clipboard.writeText(bib.textContent);
    button.textContent='Copied';
  }catch{
    window.getSelection().selectAllChildren(bib);
    button.textContent='Selected for copying';
  }
  setTimeout(()=>{button.innerHTML=initial;button.disabled=false;},2200);
};

function showClips(filter) {
  const reel=$('#clips');
  const items=filter==='featured' ? gym.videos.slice(0,4) : gym.videos.filter(v=>v[1]===filter);
  for(const preview of reel.querySelectorAll('video')) preview.pause();
  reel.replaceChildren();
  for(const [file,bench,label,time] of items) {
    const clip = document.createElement('button');
    const path = 'assets/video/'+file;
    clip.className='clip';
    clip.setAttribute('aria-label', 'Play '+label+' on '+gym.names[bench]);
    clip.innerHTML=`<span class="frame"><img src="${path}.jpg" alt=""><video loop muted playsinline preload="none" aria-hidden="true"></video><span class="play-dot">${icon('play')}</span><span class="duration">${time}</span></span><b>${label}</b><small>${gym.names[bench]}</small>`;
    const preview=clip.querySelector('video');
    clip.onpointerenter = event=>{
      if(event.pointerType!=='mouse'||matchMedia('(prefers-reduced-motion: reduce)').matches)return;
      if(!preview.src) preview.src=path+'.mp4';
      preview.muted=true;
      preview.play().then(()=> { if(!preview.paused)clip.classList.add('active'); }).catch(()=>{});
    };
    clip.onpointerleave=()=>{preview.pause();clip.classList.remove('active');};
    clip.onclick=()=>{
      clip.onpointerleave();
      $('#movie-bench').textContent=gym.names[bench]+' · Simulation';
      $('#movie-name').textContent=label;
      const v=$('#movie');
      v.poster=path+'.jpg'; v.src=path+'.mp4';
      openPanel('player');
      v.play().catch(()=>{});
    };
    reel.append(clip);
  }
}
choices('video-filters',showClips);
showClips('featured');


$('#pairs').innerHTML=gym.pairs.map(([name,b],i)=>`<button data-key="${i}" aria-pressed="${i===0}">${name}<small>${gym.names[b]}</small></button>`).join('');
let currentPair=0, reversed=false;
function showPair(){
  const [name,benchmark,a,b,desc]=gym.pairs[currentPair];
  const source=gym.names[benchmark]+' · '+(benchmark==='libero'?'Initial scenes':'Simulation frames');
  $('#pair-meta').textContent=source;
  $('#pair-description').textContent=desc;
  const tasks=[[a,'a'],[b,'b']];
  if(reversed)tasks.reverse();
  $('.pair-frames').innerHTML=tasks.map(([title,suffix],i)=>`
    <figure>
      <button type="button" aria-label="Enlarge scene for ${title}">
        <img src="assets/pairs/${name.toLowerCase()}-${suffix}.jpg" alt="${title}" width="${benchmark==='libero'?544:640}" height="${benchmark==='libero'?544:480}">
        ${icon('expand')}
      </button>
      <figcaption><span>${i?'t₂ · Target':'t₁ · Source'}</span>${title}</figcaption>
    </figure>`).join('<svg class="pair-direction" viewBox="0 0 32 20" role="img" aria-label="Both directions"><path d="M2 10h28M9 3l-7 7 7 7M23 3l7 7-7 7"/></svg>');
}
choices('pairs',key=>{currentPair=Number(key);reversed=false;showPair();});
$('#swap-pair').onclick=()=>{reversed=!reversed;showPair();};
$('.pair-frames').onclick=event=>{
  const image=event.target.closest('button')?.querySelector('img');
  if(!image)return;
  $('#pair-source').textContent=$('#pair-meta').textContent;
  $('#pair-title').textContent=image.alt;
  $('#pair-preview img').src=image.src;
  openPanel('pair-preview');
};
showPair();


const tableState={setting:'single',bench:'libero'};
const formats={
 single:{
  labels:['Zero-shot','Final','Δ (pp)','Best','IG','IS','EI','Tokens (M)'],
  signed:[2],places:[1,1,1,1,3,3,3,2],
  help:[
    ['Success (%)','Zero-shot, final and best are averages of the first, last and highest success rates for each task. Δ is the change from first to last in percentage points.'],
    ['Improvement gain (IG)','The fraction of the gap between the initial score and perfect success closed by the best version.'],
    ['Improvement sustainability (IS)','How much of the total gain a randomly sampled extension of the practice budget delivers on average.'],
    ['Evolution instability (EI)','The average gap between the best score so far and the current score across the practice budget. Lower values indicate smaller or shorter regressions.'],
    ['Tokens (M)','Mean development usage in millions of tokens over tasks with cost records. IS and EI require two or more updates. A dash marks an unreported value.']
  ]
 },
 transfer:{
  labels:['Base start','Base final','Transfer start','Transfer final','Back eval','FWT','AG','AG − FWT','BWT'],
  signed:[5,6,7,8],places:Array(9).fill(1),
  help:[
    ['Success (%)','Base starts without prior practice. Transfer starts from a version that practiced the paired source task. Back eval tests the source again after adapting to the target.'],
    ['Forward transfer (FWT)','Transfer start minus base start. This measures the initial advantage on the target.'],
    ['Adaptive gain (AG)','Transfer final minus base final. The difference AG − FWT measures how prior experience changes the amount learned during adaptation.'],
    ['Backward transfer (BWT)','Source success after adapting to the target minus source success before adaptation. Negative values indicate forgetting.']
  ]
 }
};
function currentView() {
  const {bench,setting}=tableState;
  return { ...formats[setting],rows:gym.results[bench].filter(row=>setting==='single'||row[3]).map(row=>[row[0],row[1],...row[setting==='single'?2:3]]) };
}
function showTable(){
  const {labels,rows,signed,places,help}=currentView();
  const {setting,bench}=tableState;
  const single=setting==='single';
  const title=gym.names[bench]+' · '+(single?'Single task':'Cross-task transfer');
  const heading=['Method','LLM',...labels].map(l=>`<th scope="col">${l}</th>`).join('');
  const body=rows.map(([m,llm,...numbers])=>{
    const values=numbers.map((n,i)=>{
      const label=labels[i];
      if(n===null)return `<td data-metric="${label}">–</td>`;
      const effect=signed.includes(i);
      const sign=effect&&n>0?'+':'';
      const cls=!effect||n===0?'':n>0?'pos':'neg';
      return `<td data-metric="${label}" class="${cls}">${sign}${n.toFixed(places[i])}</td>`;
    }).join('');
    return `<tr><th scope="row">${m}</th><td>${llm}</td>${values}</tr>`;
  }).join('');
  $('#results-table').innerHTML=`<table class="${setting}" aria-label="${title}"><thead><tr>${heading}</tr></thead><tbody>${body}</tbody></table>`;
  $('#results-table').scrollLeft=0;
  $('#caption').textContent=title+'. Manuscript results averaged across '+(single?'tasks':'transfer directions')+'. Success rates are percentages. Differences are in percentage points, calculated before rounding.';
  $('#metrics').innerHTML=help.map(([term,text])=>`<p><strong>${term}.</strong> ${text}</p>`).join('');
  if(!single&&bench==='dojo') $('#caption').textContent+=' ReWeave with DeepSeek covers four of six directions. ESI reports only single-task results.';
}
for (const id of ['setting','bench']) choices(id,key=>{tableState[id]=key;showTable();});
$('#export').onclick=()=>{
  const {rows,labels}=currentView();
  const {bench,setting}=tableState;
  const header=['Benchmark','Method','LLM',...labels];
  const csv=[header,...rows.map(row=>[gym.names[bench],...row])].map(row=>row.join(',')).join('\r\n');
  const url=URL.createObjectURL(new Blob(['\uFEFF',csv],{type:'text/csv;charset=utf-8;'}));
  const link=document.createElement('a');
  link.download='physical-rsi-gym-'+bench+'-'+setting+'.csv';link.href=url;
  document.body.append(link);link.click();link.remove();
  setTimeout(()=>URL.revokeObjectURL(url),2500);
};
showTable();
})();
