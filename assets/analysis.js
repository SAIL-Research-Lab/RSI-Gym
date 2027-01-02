// Figures 6 and 7. Data and marker semantics follow the two PDF figures linked below.
(() => {
  const root=document.getElementById('analysis');
  const benchmarks=['LIBERO-PRO','RoboDojo'];
  const orders=[
    [['ASPIRE',28.5,75],['HarnessPAI',1.7,37.5],['RPent',18.8,100],['ReWeave',2.1,50],['Zetta',5.8,25]],
    [['ASPIRE',17.2,66.7],['HarnessPAI',23.6,66.7],['RPent',16.1,100],['EmbodiedEvo',23.7,100],['ReWeave',20,75]]
  ];
  // For each benchmark: Code as Policy, then Agent as Policy.
  const success=[[[3.7,30.8,91.4],[62.1,73.8,90]],[[2.3,14.9,78],[63.1,64.4,78.4]]];
  // Vector vertices in execution-modes.pdf, converted back to (drop in pp, CCDF in %).
  const forgetting=[
    [
      [[0,18.75],[6.667,15.625],[57.143,12.5],[76.19,9.375],[90.476,6.25],[95.238,3.125],[100,0]],
      [[0,31.25],[6.667,9.375],[13.333,6.25],[20,3.125],[46.667,0]]
    ],[
      [[0,30],[2.821,25],[9.091,20],[38.788,15],[70.606,10],[81.818,5],[93.333,0]],
      [[0,50],[2.121,46.667],[4.848,43.333],[6.667,33.333],[13.333,26.667],[20,20],[26.667,13.333],[33.333,6.667],[40,3.333],[80,0]]
    ]
  ];
  const controls=(id,number)=>`<div class="an-controls">
    <a href="assets/${id}.pdf" target="_blank" rel="noopener">Figure ${number} (PDF) ↗</a>
    <button type="button" aria-label="Replay Figure ${number}"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 10a9 9 0 1 1 2 8M3 4v6h6"/></svg>Replay</button>
  </div>`;
  const plots=(kind,title)=>benchmarks.map((name,i)=>`
    <figure data-kind="${kind}" data-bench="${i}">
      <figcaption>${name}</figcaption>
      <svg role="img" aria-label="${name} · ${title}"></svg>
      ${kind==='ccdf'?'<div class="an-rates"><span></span><span></span></div>':''}
    </figure>`).join('');
  root.innerHTML=`<div class="wrap">
    <p class="kicker">06 / Further analysis</p>
    <article id="task-order">
      <div class="an-heading"><h2>Sensitivity to Task Order</h2>${controls('task-order',6)}</div>
      <p>Reversing task order changed final performance in <strong>67.6%</strong> of comparisons. The mean absolute change was <strong>15.0 percentage points</strong>.</p>
      <div class="an-key"><span><i></i>Change magnitude (pp)</span><span><i></i>Change frequency (%)</span></div>
      <div class="an-pair">${plots('order','Performance changes after reversing task order')}</div>
    </article>
    <article id="execution-modes">
      <div class="an-heading"><h3>Code as Policy or Agent as Policy?</h3>${controls('execution-modes',7)}</div>
      <p>Agents that reason at each step start ahead of generated programs. After practice, the gap falls below two percentage points on both benchmarks. Agents also forget previous skills more often.</p>
      <div class="an-key">
        <span><svg viewBox="0 0 34 16" aria-hidden="true"><path d="M1 8H33"/><circle cx="17" cy="8" r="5" fill="white"/></svg>Code as Policy (CaP)</span>
        <span><svg viewBox="0 0 34 16" aria-hidden="true"><path d="M1 8H33"/><path d="M17 1l7 7-7 7-7-7Z" fill="currentColor" stroke="white" stroke-width="1"/></svg>Agent as Policy (AaP)</span>
      </div>
      <div class="an-pair an-modes">
        <div><h4>Capability Acquisition</h4><div class="an-pair">${plots('stages','Target success at three adaptation stages')}</div></div>
        <div><h4>Capability Forgetting</h4><div class="an-pair">${plots('ccdf','Share of cases losing more than a given number of points')}</div>
          <label class="an-cutoff">Loss above <output for="threshold">0 pp</output>
            <input id="threshold" type="range" min="0" max="100" value="0" aria-label="Forgetting threshold in percentage points">
          </label>
        </div>
      </div>
      <p class="an-note">Move along the step curves to compare the share of cases where the original score fell by more than the selected number of percentage points.</p>
    </article>
  </div>`;
  const navy='#1c3048', red='#970f19';
  const arrow=(x,y,up)=>`<path fill="#293c54" d="M${x} ${y}${up?'l-4 8h8Z':'l-8-4v8Z'}"/>`;
  const mark=(x,y,agent)=>agent
    ?`<path d="M${x} ${y-6}l6 6-6 6-6-6Z" stroke="white" stroke-width="1.1" fill="${red}"/>`
    :`<circle cx="${x}" cy="${y}" r="5.5" stroke="${navy}" stroke-width="2.5" fill="white"/>`;

  const threshold=root.querySelector('#threshold');
  const readers=[];
  threshold.oninput=()=>{
    root.querySelector('output').value=threshold.value+' pp';
    for(const read of readers)read(Number(threshold.value));
  };

  // Use the actual width of each plot so axis labels remain readable at phone sizes.
  const resize=new ResizeObserver(entries=>{
    for(const {target:svg,contentRect} of entries){
      const w=Math.round(contentRect.width);
      if(+svg.dataset.width===w)continue;
      svg.dataset.width=w;
      const {kind,bench}=svg.parentElement.dataset;
      const order=kind==='order', steps=kind==='ccdf', compact=w<490;
      const left=order?26:34, right=w-(order?45:12);
      const x=n=>left+(right-left-10)*n/100;
      const base=order?Math.min(259,Math.max(192,w*.46)):199;
      const yMax=steps||order?50:100;
      const y=n=>base-(base-(order?33:41))*n/yMax;
      const label=(x,y,str,anchor='middle')=>`<text x="${x}" y="${y}" text-anchor="${anchor}">${str}</text>`;
      let chart=(yMax===50?[0,10,20,30,40,50]:[0,25,50,75,100]).map(tick=>`
        <path d="M${left} ${y(tick)}H${right}" stroke="#dfe6ee"/>
        ${label(left-7,y(tick)+4,tick,'end')}
        ${order&&tick?label(right+6,y(tick)+4,tick*2+'%','start'):''}`).join('');
      chart+=`<path stroke="#293c54" stroke-width="1.4" fill="none" d="M${left} 13V${base}H${right+6}${order?`M${right} ${base}V13`:''}"/>
        ${arrow(left,7,true)}${arrow(right+10,base,false)}`;
      if(order){
        const stride=(right-left)/5, barWidth=stride*.35;
        chart+=arrow(right,7,true);
        orders[bench].forEach(([method,magnitude,freq],k)=>{
          const center=left+stride*(k+.5);
          const secondLine=compact && k%2;
          chart+=label(center,base+(secondLine?37:19),method);
          [magnitude,freq].forEach((value,i)=>{
            const cx=center+(i ? .22 : -.22)*stride, top=y(i?value/2:value);
            const str=i?value+'%':value.toFixed(1);
            const stagger=w<350&&bench==='0'&&k===1&&i===1;
            chart+=`<rect class="an-bar" x="${cx-barWidth/2}" y="${top}" width="${barWidth}" height="${base-top}" fill="${i?'#e6adae':'#a8c3df'}"/>
              <g class="an-value" fill="${i?'#b1242f':'#225c9e'}">${label(cx,top-(stagger?22:7),str)}</g>`;
          });
        });
      }else{
        chart+=label(left+9,12,steps?'CCDF (%)':'Target success (%)','start');
        const ticks=steps?[0,25,50,75,100]:[10,50,90];
        chart+=ticks.map((n,k)=>label(x(n),base+19,steps?n:['Initial','After t₁','After t₂'][k])).join('');
        chart+=`<g font-weight="560">${label((left+right)/2,base+43,steps?'Forgetting magnitude (pp)':'Adaptation stage')}</g>`;
        let lines='',points='';
        for(const i of [0,1]){
          const color=i?red:navy;
          if(steps){
            const data=forgetting[bench][i], rate=data[0][1];
            const path='M'+left+' '+y(rate)+data.slice(1).map(([drop,share])=>`H${x(drop)}V${y(share)}`).join('');
            lines+=`<path d="${path}" stroke="${color}"/>`;
            points+=`<g class="an-value" fill="${color}">
              ${!i?`<path d="M${left} ${y(rate)}l42 -9" stroke="${color}" stroke-width="1.15"/>`:''}
              ${mark(left,y(rate),i)}
              ${label(left+(i?14:46),y(rate)-(i?8:9),rate.toFixed(1),'start')}
            </g>`;
          }else{
            const data=success[bench][i];
            lines+=`<path stroke="${color}" d="M${data.map((v,k)=>x(ticks[k])+' '+y(v)).join('L')}"/>`;
            data.forEach((v,k)=>{
              const cx=x(ticks[k]), cy=y(v);
              const below=k===2&&(bench==='0'?i:!i);
              const tx=k===1&&!i?cx-12:cx;
              points+=`<g class="an-value" fill="${color}">${mark(cx,cy,i)}${label(tx,cy+(below?23:-12),v.toFixed(1))}</g>`;
            });
          }
        }
        chart+=`<g class="an-draw" fill="none" stroke-width="2.9">${lines}</g>${points}`;
      }
      svg.setAttribute('viewBox',`0 0 ${w} ${base+(order&&!compact?27:50)}`);
      svg.innerHTML=chart;
      if(steps){
        const rates=svg.parentElement.querySelectorAll('.an-rates span');
        svg.insertAdjacentHTML('beforeend','<g class="an-guide"></g>');
        const guide=svg.querySelector('.an-guide');
        readers[bench]=cutoff=>{
          const px=x(cutoff);
          let trace=`<path d="M${px} 36V${base}" stroke="#6e879e" stroke-dasharray="3 3"/>`;
          forgetting[bench].forEach((series,i)=>{
            const rate=series.findLast(([drop])=>drop<=cutoff)[1];
            rates[i].textContent=(i?'AaP ':'CaP ')+rate.toFixed(1)+'%';
            trace+=mark(px,y(rate),i);
          });
          guide.innerHTML=cutoff?trace:'';
        };
        readers[bench](Number(threshold.value));
        svg.onpointermove=svg.onclick=event=>{
          if(event.type==='pointermove' && event.pointerType!=='mouse')return;
          threshold.value=100*(event.clientX-svg.getBoundingClientRect().left-left)/(x(100)-left);
          threshold.oninput();
        };
      }
    }
  });
  const reveal=new IntersectionObserver(entries=>{
    for(const {target,intersectionRatio} of entries)if(intersectionRatio>=.55){
      reveal.unobserve(target);
      target.classList.add('an-ready');
    }
  },{threshold:.55});
  for(const article of root.querySelectorAll('article')){
    const graphs=article.querySelectorAll('figure svg');
    graphs.forEach(svg=>{resize.observe(svg);reveal.observe(svg);});
    article.querySelector('button').onclick=()=>{
      if(article.id==='execution-modes'){threshold.value=0;threshold.oninput();}
      graphs.forEach(svg=>svg.classList.remove('an-ready'));
      void article.offsetWidth;
      graphs.forEach(svg=>reveal.observe(svg));
    };
  }
})();
