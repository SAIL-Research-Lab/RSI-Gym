// Figure 5. Marker centers and frontiers from Pareto-Logos.pdf, on the paper's shared tasks.
(() => {
  const methods = ['ASPIRE','HarnessPAI','RPent','ReWeave','Zetta','EmbodiedEvo','ESI'];
  const models = {Claude:'Claude Opus 5.5',GPT:'GPT-6.2 Astra',DeepSeek:'DeepSeek-V4.1-Flash'};
  const scenarios = ['Physical steps (k)','Training + 10 episodes (M tokens)','Training + 100 episodes (M tokens)'];
  const benchmarks = ['LIBERO-PRO','RoboDojo'];
  // Method, model, final success (%), physical steps (k), then tokens (M) for 10 and 100 deployments.
  const points = [
    [
      ['ASPIRE','Claude',100,32.17,44.23,44.23],['ASPIRE','DeepSeek',88.1,84.08,59.18,59.18],
      ['HarnessPAI','DeepSeek',98.9,48.77,28.54,28.54],['HarnessPAI','GPT',98.9,22.38,5.38,5.38],
      ['RPent','DeepSeek',75.6,2.15,73.87,586.91],['RPent','GPT',66.7,1.59,28.42,223.36],
      ['ReWeave','DeepSeek',98.9,6.77,96.89,197.38],['ReWeave','GPT',90,8.24,39.86,79.61],
      ['Zetta','DeepSeek',55.6,34.67,7.76,8.01],['Zetta','GPT',42.2,5.62,8.98,8.98]
    ],[
      ['ASPIRE','Claude',72.7,19.95,127.7,127.7],['ASPIRE','DeepSeek',28.6,35.71,53.95,53.95],
      ['ESI','DeepSeek',28.3,17.3,400.07,938.81],['ESI','GPT',76.7,16.31,316.2,773.34],
      ['EmbodiedEvo','DeepSeek',67.2,.96,67.43,541.69],['EmbodiedEvo','GPT',83.9,.38,23.23,190.40],
      ['HarnessPAI','DeepSeek',67,90.17,243.97,243.97],['HarnessPAI','GPT',90.5,40.45,82.69,82.69],
      ['RPent','DeepSeek',54.7,.47,80.02,671.24],['RPent','GPT',82.2,1.49,40.59,305.02],
      ['ReWeave','DeepSeek',80,14.89,186.49,261.61],['ReWeave','GPT',86.7,13.94,99.78,265.37]
    ]
  ];
  const frontiers = [[[5,4,6,0],[3,0],[3,0]],[[5,11,7],[5,7],[1,7]]];
  const root = document.createElement('section');
  root.id = 'cost';
  root.setAttribute('aria-labelledby','cost-title');
  root.innerHTML = `<div class="wrap">
    <div class="f-index">05 / Cost–performance</div>
    <div class="pc-intro">
      <div>
        <h2 id="cost-title">Cost–Performance Trade-offs</h2>
        <p>Agents that reason on every run keep spending tokens. A generated program can run again without another model call. The red line connects the best success rates available at each cost.</p>
      </div>
      <div class="pc-outcome">
        <h3>Share of frontier points using Agent as Policy</h3>
        <dl>${['Physical steps','10 episodes','100 episodes'].map((label,i)=>`
          <div><dt>${label}</dt><dd>${['71.4','25.0','0'][i]}<small>%</small></dd></div>`).join('')}</dl>
      </div>
    </div>
    <div class="pc-legend">
      <div>
        <div class="pc-methods">${methods.map(name=>`<span><img alt="" src="assets/logo/${name}.png">${name}</span>`).join('')}</div>
        <div class="pc-models">${Object.entries(models).map(([key,name])=>`<span><i style="color:var(--pc-${key})"></i>${name}</span>`).join('')}
          <span><b></b>Pareto frontier</span>
        </div>
      </div>
      <button type="button" class="pc-replay" aria-label="Replay Pareto frontiers"><svg aria-hidden="true" viewBox="0 0 24 24"><path d="M3 10a9.1 9.1 0 1 1 2 8M3 4v6h6"/></svg>Replay</button>
    </div>
    <div class="pc-charts"></div>
    <p class="pc-caption">Each logo represents a method and model on shared tasks. Costs use a log scale. Frontier shares combine both benchmarks (5 of 7, 1 of 4 and 0 of 4). Coordinates are approximate, read from <a href="https://arxiv.org/pdf/2612.50975#page=12" target="_blank" rel="noopener">Figure 5</a>.</p>
  </div>`;
  document.getElementById('findings').append(root);
  const charts = root.querySelector('.pc-charts');
  for(const [j,bench] of benchmarks.entries()){
    const row = document.createElement('div');
    row.className='pc-row';
    row.innerHTML=`<h3>${bench}</h3>`;
    charts.append(row);
    const yticks=j?[20,40,60,80,100]:[40,50,60,70,80,90,100];
    const y=n=>31+198*(100-n)/(100-yticks[0]);
    for(const [i,label] of scenarios.entries()){
      const [low,high,ticks]=i
        ? j?[16,1300,[20,50,100,200,500,1000]]:[4.2,720,[5,10,30,100,300]]
        : j?[.3,140,[.5,2,10,50,100]]:[.8,130,[1,2,5,10,20,50,100]];
      const x=n=>56+327*Math.log(n/low)/Math.log(high/low);
      const pos=points[j].map(d=>[x(d[3+i]),y(d[2])]);
      const frontier=frontiers[j][i];
      const panel=document.createElement('figure');
      panel.className='pc-panel';
      panel.innerHTML=`<svg viewBox="0 0 401 292" role="group" aria-label="${bench} · Final success vs. ${label}">
        <g class="pc-grid">
          ${ticks.map(v=>`<path d="M${x(v)} 14V235"/><text x="${x(v)}" y="254" text-anchor="middle">${v}</text>`).join('')}
          ${yticks.map(v=>`<path d="M56 ${y(v)}H387"/><text x="48" y="${y(v)+5}" text-anchor="end">${v}</text>`).join('')}
        </g>
        <path class="pc-axis" d="M56 10V236H392"/>
        <path d="M56 6l-4 11 4-2 4 2zm341 230-11-4 2 4-2 4z" fill="#455b74"/>
        <g class="pc-title" text-anchor="middle">
          <text transform="translate(13 123) rotate(-90)">Final success (%)</text>
          <text x="219" y="281">${label}</text>
        </g>
        ${frontier.slice(1).map((k,step)=>{
          const d=`M${pos[frontier[step]]}L${pos[k]}`;
          const id=`pc-segment-${j}-${i}-${step}`;
          return `<mask id="${id}" maskUnits="userSpaceOnUse" x="0" y="0" width="401" height="292">
            <path class="pc-trace" style="--n:${step}" d="${d}" pathLength="1" stroke="white" stroke-width="6" stroke-dasharray="1" stroke-linecap="butt"/>
          </mask>
          <path class="pc-frontier" d="${d}" mask="url(#${id})"/>`;
        }).join('')}
        ${frontier.map((k,step)=>`<circle class="pc-halo" style="--n:${step}" cx="${pos[k][0]}" cy="${pos[k][1]}" r="13.5"/>`).join('')}
        ${points[j].map(([method,model,score,...cost],k)=>{
          const details=`${method} · ${models[model]}\n${score}% success · ≈${+cost[i].toPrecision(3)}${i?'M tokens':'k steps'}`;
          return `<g class="pc-point" transform="translate(${pos[k]})" role="button" aria-label="${details}" tabindex="${k===0?0:-1}">
            <g class="pc-symbol">
              <circle r="10.4" stroke="var(--pc-${model})" stroke-width="2.35" fill="white"/>
              <image href="assets/logo/${method}.png" x="-7.55" y="-7.55" width="15.1" height="15.1" class="${method==='ESI'?'pc-esi':''}"/>
            </g>
          </g>`;
        }).join('')}
      </svg><figcaption hidden class="pc-tip"></figcaption>`;
      row.append(panel);
      const tooltip=panel.querySelector('.pc-tip');
      const markers=panel.querySelectorAll('.pc-point');
      markers.forEach((marker,k)=>{
        marker.onpointerenter=marker.onfocus=marker.onclick=()=>{
          tooltip.textContent=marker.getAttribute('aria-label');
          tooltip.style.left=`clamp(var(--pc-half),${pos[k][0]/401*100}%,100% - var(--pc-half))`;
          tooltip.style.top=pos[k][1]/292*100+'%';
          tooltip.classList.toggle('pc-below',pos[k][1]<110);
          tooltip.hidden=false;
        };
        marker.onblur=marker.onpointerleave=()=>tooltip.hidden=true;
        marker.onkeydown=e=>{
          if(e.key==='Escape')tooltip.hidden=true;
          const delta={ArrowDown:1,ArrowRight:1,ArrowUp:-1,ArrowLeft:-1}[e.key];
          if(!delta)return;
          e.preventDefault();
          const next=markers[(k+delta+markers.length)%markers.length];
          marker.tabIndex=-1;
          next.tabIndex=0;
          next.focus();
        };
      });

    }
  }
  // Observe the plots themselves so the trigger also works after a viewport resize.
  const wide=matchMedia('(min-width:961px)');
  const panels=charts.querySelectorAll('.pc-panel');
  const enter=new IntersectionObserver(entries=>{
    for(const {target,intersectionRatio} of entries){
      if(intersectionRatio<.6)continue;
      if(wide.matches){
        panels.forEach(panel=>panel.classList.add('pc-shown'));
        enter.disconnect();
        break;
      }
      target.classList.add('pc-shown');
      enter.unobserve(target);
    }
  },{threshold:.6});
  panels.forEach(panel=>enter.observe(panel));
  root.querySelector('.pc-replay').onclick=()=>{
    root.classList.add('pc-play');
    enter.disconnect();
    panels.forEach(panel=>panel.classList.remove('pc-shown'));
    void charts.offsetWidth;
    panels.forEach(panel=>enter.observe(panel));
  };
})();
