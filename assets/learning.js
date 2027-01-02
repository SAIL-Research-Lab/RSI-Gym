// The two plots follow Figure 1 of the manuscript. Coordinates are in percentage points.
(() => {
  const root = document.getElementById('findings');
  const navy = '#1b3048', blue = '#516b84', red = '#a10e22', sky = '#236898';
  const patterns = [
    ['Plateau', blue, 'ring', [30,55,65,69,70,70,70,70,70]],
    ['Regression', red, 'dot', [30,44,60,62,65,44,35,47,70]],
    ['Steady', navy, 'square', [30,35,40,45,50,55,60,65,70]],
    ['Breakthrough', sky, 'diamond', [30,30,31,31,32,33,38,59,70]]
  ];
  const transfer = [
    ['Task A', navy, 'square', [.6,21,52,65,83,91.1,86,70,50,43,38.7]],
    ['B from A', red, 'dot', [37.5,43,50,59,65,69]],
    ['B from scratch', blue, 'ring', [.6,6,17,32,54,91.1]]
  ];
  function mark(type,color,x,y,r){
    if(type==='square') return `<rect x="${x-r}" y="${y-r}" width="${r*2}" height="${r*2}" fill="${color}" stroke="white" stroke-width="1.3"/>`;
    if(type==='diamond') return `<path d="M${x-r} ${y}l${r} ${-r} ${r} ${r} ${-r} ${r}Z" fill="white" stroke="${color}" stroke-width="2.4"/>`;
    return type==='ring'
      ? `<circle cx="${x}" cy="${y}" r="${r-1}" fill="white" stroke="${color}" stroke-width="2.4"/>`
      : `<circle cx="${x}" cy="${y}" r="${r}" fill="${color}" stroke="white" stroke-width="1.3"/>`;
  }
  function legend(series){
    return `<div class="learn-key">${series.map(([name,color,type])=>
      `<span style="color:${color}"><svg width="28" height="14" aria-hidden="true"><path d="M1 7H27" stroke="${color}" stroke-width="2.5" stroke-dasharray="${type==='ring'||type==='diamond'?'5 4':'none'}"/>${mark(type,color,14,7,5)}</svg>${name}</span>`).join('')}</div>`;
  }
  const replay=`<button class="learn-replay" type="button"><svg width="16" height="16" viewBox="0 0 20 20" aria-hidden="true"><path d="M3 3V8H8 M3.4 8a7 7 0 1 1 .8 6" stroke="currentColor" stroke-width="1.8" fill="none"/></svg>Replay</button>`;
  root.insertAdjacentHTML('beforeend',`
    <section id="dynamics" aria-labelledby="f-dyn">
      <div class="wrap f-columns">
        <div class="f-copy">
          <div class="f-index">03 / Improvement dynamics</div>
          <h2 id="f-dyn" class="takeaway"><span>Takeaway 1.</span> Similar gains, different improvement dynamics.</h2>
          <p>All four paths start at 30% and end at 70%. One rises steadily. Another drops 30 points before it recovers. A final score hides that difference.</p>
          <div class="f-stat">66.7<span>%</span></div>
          <p>54 of 81 trajectories with multiple updates had at least one drop in performance.</p>
        </div>
        <div class="f-chart learn-chart">
          <div class="learn-paper">
            ${legend(patterns)}
            <svg class="learn-plot" role="img" aria-label="Four paths from 30% to 70% success. The red path drops from 65% to 35% before recovering."></svg>
          </div>
          <div class="learn-tools">
            <a class="learn-source" href="https://arxiv.org/pdf/2612.50975#page=2" target="_blank" rel="noopener">Figure 1 · Improvement patterns</a>
            ${replay}
          </div>
        </div>
      </div>
      <dl class="wrap measure-key">
        <div><dt><span>IG</span> Improvement Gain</dt><dd>The fraction of the gap to perfect performance that the best version closes.</dd></div>
        <div><dt><span>IS</span> Improvement Sustainability</dt><dd>The share of total progress that a random extension of the practice budget delivers on average.</dd></div>
        <div><dt><span>EI</span> Evolution Instability</dt><dd>The average shortfall from the best score so far, weighted by the budget spent at each stage.</dd></div>
      </dl>
    </section>
    <div id="scatter"></div>
    <section id="protocol" aria-labelledby="protocol-title">
      <div class="wrap" id="transfer">
        <div class="f-index">04 / Cross-task transfer</div>
        <div class="transfer-head">
          <h2 id="protocol-title">What carries over?</h2>
          <a href="#evaluation">Task pairs ${icon('down')}</a>
        </div>
        <div class="transfer-grid">
          <figure class="f-chart learn-chart">
            <div class="transfer-tools">${legend(transfer)}${replay}</div>
            <svg class="learn-plot" role="img" aria-label="Task A success falls 52.4 points after the switch to B. On task B the transfer advantage changes from plus 36.9 points to minus 22.0 points."></svg>
            <figcaption class="f-note">
              <span>ASPIRE · DeepSeek-V4.1-Flash · LIBERO-PRO</span>
              <a href="https://arxiv.org/pdf/2612.50975#page=2" target="_blank" rel="noopener">Figure 1</a>
            </figcaption>
          </figure>
          <figure class="f-chart protocol-figure"></figure>
        </div>
        <dl class="effect-key">
          <div><dt>FWT</dt><dd>Initial advantage on B</dd></div>
          <div><dt>AG</dt><dd>Final advantage on B</dd></div>
          <div><dt>BWT</dt><dd>Change on A after practicing B</dd></div>
        </dl>
      </div>
    </section>
    <div id="heatmaps"></div>`);

  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  const clamp=t=>Math.max(0,Math.min(1,t));
  const smooth=t=>t*t*(3-2*t);

  for(const chart of root.querySelectorAll('.learn-chart')){
    const svg=chart.querySelector('.learn-plot');
    const single=!!chart.closest('#dynamics');
    const series=single?patterns:transfer;
    let frame, started=false, time=0, width=0;
    let paint;
    function layout(){
      width=svg.clientWidth;
      const compact=width<475;
      const left=compact?28:36, right=width-(single?17:(compact?78:118));
      const top=single?24:42, bottom=top+Math.min(315,Math.max(190,width*.43));
      const x=v=>left+(right-left)*v/100;
      const y=v=>bottom-(bottom-top)*(single?(v-20)/60:v/100);
      const label=(a,b,s,anchor='middle',color=blue,weight=500)=>
        `<text x="${a}" y="${b}" text-anchor="${anchor}" style="fill:${color};font-weight:${weight}">${s}</text>`;
      const path=(d,c=blue,dash='none',w=1)=>
        `<path d="${d}" fill="none" stroke="${c}" stroke-width="${w}" stroke-dasharray="${dash}"/>`;
      const coords=series.map(([, , ,values],i)=>values.map((v,k)=>[x(single?k*12.5:k*10+(i?50:0)),y(v)]));
      const line=coords=>coords.map(p=>p.join(' ')).join('L');
      svg.style.height=(bottom+51)+'px';
      let axes=label(0,13,'Success rate (%)','start',blue,600);
      for(const v of single?[20,40,60,80]:[0,25,50,75,100]){
        axes+=path(`M${left} ${y(v)}H${right}`,'#e6ebf1')+label(left-7,y(v)+4,v,'end');
      }
      for(const v of [0,25,50,75,100])axes+=label(x(v),bottom+19,v);
      axes+=path(`M${left} ${top}V${bottom}H${right}`,navy)+label(x(50),bottom+42,single?'Budget used (%)':'Adaptation progress (%)','middle',navy,620);
      if(!single){
        axes+=path(`M${x(50)} ${top-9}V${bottom}`,blue,'5 5',1.5)+label(x(50),top-17,'Task switch','middle',navy,650);
      }
      const curves=series.map(([,c,type],i)=>
        path('M'+line(coords[i]),c,['diamond','ring'].includes(type)?'8 6':'none',compact?2.1:3)+
        coords[i].map(([a,b])=>mark(type,c,a,b,compact?3.8:5.1)).join('')).join('');
      if(single){
        // Draw all trajectories against the same budget clock. The last red segment
        // crosses the previous best (65) between the 87.5% and 100% checkpoints.
        const peak=x(87.5+12.5*18/23);
        const loss=[...coords[1].slice(4,8),[peak,y(65)]];
        svg.innerHTML=axes+`
          <g class="learn-loss">
            <path d="M${line(loss)}Z" fill="#f7dade"/>
            ${path(`M${x(50)} ${y(65)}H${peak}`,red,'5 5',1.65)}
          </g>
          <defs><clipPath id="learn-draw"><rect x="${left-8}" width="0" height="${bottom+8}"/></clipPath></defs>
          <g clip-path="url(#learn-draw)">
            ${curves}
            ${mark('dot',navy,left,y(30),5.5)}${mark('dot',navy,right,y(70),5.5)}
          </g>`;
        const clip=svg.querySelector('#learn-draw rect'),shade=svg.querySelector('.learn-loss');
        paint=t=>{
          const progress=clamp((t-.06)/.78);
          clip.setAttribute('width',progress*(right-left+16));
          shade.style.opacity=smooth(clamp((t-.84)/.16));
        };
      }else{
        const ag=right+(compact?8:14), back=right+(compact?18:29), forward=x(50)-(compact?9:16);
        svg.innerHTML=axes+`
          <defs><clipPath id="learn-trace"><rect x="${left-8}" width="0" height="${bottom+9}"/></clipPath></defs>
          <g clip-path="url(#learn-trace)">
            ${path(`M${left} ${y(.6)}H${x(50)}`,blue,'7 6',2.5)}
            ${curves}
          </g>
          <g class="learn-effects"></g>`;
        const clip=svg.querySelector('#learn-trace rect'), effects=svg.querySelector('.learn-effects');
        const guides=path(`M${x(50)} ${y(91.1)}H${back}`,blue,'4 5',1.5)+path(`M${right+4} ${y(38.7)}H${back}`,navy)+path(`M${right+4} ${y(69)}H${ag}`,red);
        // All three effects share one clock. Wait for the last marker before drawing any arrows.
        paint=t=>{
          const progress=clamp(t/.68);
          clip.setAttribute('width',progress*(right-left+16));
          const k=clamp((t-.71)/.29);
          if(!k){effects.replaceChildren();return;}
          let arrows='';
          for(const [u,start,end,code,value,c] of [
            [forward,.6,37.5,'FWT','+36.9',red],
            [ag,91.1,69,'AG','−22.0',red],
            [back,91.1,38.7,'BWT','−52.4',navy]
          ]){
            const a=y(start), b=y(end), mid=(a+b)/2;
            const half=(b-a)/2*smooth(clamp(k*1.5)), dir=Math.sign(b-a);
            const lo=mid-half,hi=mid+half;
            const tx=code==='FWT'?u-6:back+6, anchor=code==='FWT'?'end':'start';
            arrows+=path(`M${u} ${lo}V${hi}M${u-3} ${lo+5*dir}L${u} ${lo}L${u+3} ${lo+5*dir}M${u-3} ${hi-5*dir}L${u} ${hi}L${u+3} ${hi-5*dir}`,c,'none',1.8);
            const textY=mid+(code==='BWT'?6:0);
            arrows+='<g opacity="'+clamp(2*k-1)+'">'+label(tx,textY-2,code,anchor,c,700)+label(tx,textY+13,value+' pp',anchor,c,640)+'</g>';
          }
          effects.style.opacity=clamp(k*5);
          effects.innerHTML=guides+arrows;
        };
      }
      paint(time);
    }
    function play(manual=false){
      started=true;
      cancelAnimationFrame(frame);
      const start=performance.now();
      const duration=single?4200:4800;
      function tick(now){
        time=reduced.matches && !manual?1:clamp((now-start)/duration);
        paint(time);
        if(time<1)frame=requestAnimationFrame(tick);
      }
      tick(start);
    }
    layout();
    new ResizeObserver(()=>{if(svg.clientWidth!==width)layout();}).observe(svg);
    chart.querySelector('.learn-replay').onclick=()=>play(true);
    const entrance=new IntersectionObserver(([entry])=>{
      if(entry.intersectionRatio>=.5){
        entrance.disconnect();
        if(!started)play();
      }
    },{threshold:.5});
    entrance.observe(svg);
  }
})();
