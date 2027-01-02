// arXiv:2612.50975, Figure 4, page 11. Keep the PDF's marker centers
// (in page points) and sRGB fills. The plot does not report exact per-run EI.
(() => {
  const points = [
    [
      [98.641,164.938,"#c69491"],[102.098,164.938,"#4b6d89"],[105.555,164.938,"#4b6d89"],[109.012,164.938,"#4b6d89"],
      [112.469,164.938,"#4b6d89"],[115.926,164.938,"#c6a2a0"],[119.384,164.938,"#bbb1b4"],[122.841,164.938,"#4b6d89"],
      [126.298,164.938,"#4b6d89"],[129.755,164.938,"#4b6d89"],[133.212,164.938,"#c6a3a2"],[136.669,164.938,"#c5b4b4"],
      [140.127,164.938,"#bf716d"],[143.584,164.938,"#4b6d89"]
    ],
    [
      [165.676,160.431,"#4b6d89"],[165.676,150.434,"#b9b0b4"],[169.345,149.924,"#c5a9a8"],[163.024,147.849,"#c5a8a7"],
      [159.321,147.745,"#889aaf"],[165.676,140.858,"#4b6d89"],[169.061,139.354,"#c5b0af"],[162.706,138.645,"#b2adb3"],
      [165.676,136.355,"#c68c88"],[163.679,133.236,"#4b6d89"],[167.249,132.251,"#9ba2b1"],[165.676,128.857,"#a8a8b2"],
      [168.311,126.254,"#c68f8b"],[163.455,125.893,"#c6a5a3"],[159.775,125.473,"#c3b4b5"],[171.476,124.33,"#4b6d89"],
      [156.28,124.249,"#bcb1b4"],[175.057,123.387,"#97a0b1"],[165.676,122.123,"#c6a2a1"],[162.647,119.993,"#4b6d89"],
      [168.292,119.501,"#9da3b1"],[171.995,119.441,"#8f9db0"],[165.676,116.805,"#909db0"],[161.274,116.553,"#c69693"],
      [157.58,116.284,"#c6918e"],[169.919,116.174,"#a3a6b2"],[173.701,116.153,"#96a0b1"],[177.271,115.167,"#929eb0"],
      [163.824,113.598,"#b5aeb4"],[166.97,111.642,"#9ba2b1"],[160.803,111.455,"#c5b4b4"],[170.532,110.628,"#c6a6a4"],
      [165.676,105.33,"#4b6d89"]
    ],
    [
      [210.24,164.938,"#8b9bb0"],[206.536,164.938,"#4b6d89"],[213.944,164.938,"#4b6d89"],[210.24,154.607,"#c5adac"],
      [213.594,153.035,"#4b6d89"],[207.797,151.823,"#92302f"],[210.24,148.837,"#4b6d89"],[207.682,146.159,"#4b6d89"],
      [211.13,144.805,"#c6a19f"],[214.628,143.59,"#c69996"],[210.24,134.949,"#c78783"],[207.074,133.028,"#c69492"],
      [213.29,132.848,"#a9a9b2"],[210.24,130.087,"#c69896"],[205.357,129.747,"#4b6d89"],[210.24,125.138,"#c7807b"],
      [213.92,124.719,"#9da3b1"],[206.838,123.675,"#c69794"],[211.289,121.586,"#c27571"],[214.791,120.38,"#c5aeae"],
      [205.375,120.272,"#4b6d89"],[210.24,116.544,"#c5b5b5"],[213.923,116.156,"#4b6d89"],[206.604,115.838,"#949fb0"],
      [216.946,114.016,"#4b6d89"],[203.757,113.469,"#a8504e"],[210.24,112.593,"#4b6d89"],[200.206,112.417,"#4b6d89"],
      [213.848,111.755,"#aeabb3"],[219.673,111.51,"#4b6d89"],[223.376,111.441,"#8b9bb0"],[210.24,94.749,"#c5adac"]
    ]
  ];
  const groups = [
    ['IG = 0', 'The best version never beat the starting score. Sustainability is zero by definition, but the robot can still lose ground.'],
    ['0 < IG < 1', 'These runs improved without reaching perfect success. Higher dots indicate larger gains, on average, from extending practice.'],
    ['IG = 1', 'All 32 reached perfect success at least once. The warmer dots show that some versions also fell well below their earlier best.']
  ];
  const replay = '<button class="ev-replay" type="button"><span aria-hidden="true">↻</span> Replay</button>';
  const scatter = document.getElementById('scatter');
  scatter.innerHTML = `
    <div class="wrap ev-split">
      <div>
        <a class="ev-eyebrow" href="https://arxiv.org/pdf/2612.50975#page=11" target="_blank" rel="noopener">Figure 4a · Improvement dynamics ↗</a>
        <h3>A perfect score can hide setbacks.</h3>
        <p>Each dot represents one run. Higher dots show more sustained progress (IS). Redder dots show larger or longer setbacks (EI).</p>
        <div class="ev-group-note" aria-live="polite"></div>
      </div>
      <figure aria-label="Improvement dynamics grouped by improvement gain">
        <div class="ev-top">
          <div class="ev-gradient"><b>EI</b> 0 <i></i> 0.8</div>${replay}
        </div>
        <div class="ev-graph">
          <div class="ev-y"><b>IS</b>${Array.from({length:8},(_,i)=>`<span>${((7-i)/10).toFixed(1)}</span>`).join('')}</div>
          <svg viewBox="97.408 90.03 136.536 74.908" role="img" aria-label="Runs with zero, partial and full gain. Even at full gain, sustainability ranges from zero to over 0.6.">
            ${Array.from({length:8},(_,i)=>`<path d="M97.408 ${90.03+i*10.7011} h136.536" stroke="#cbd7e4" stroke-width=".27"/>`).join('')}
            <g class="ev-marks">${points.map((set,i)=>`<g>${set.map(([x,y,fill])=>
              `<circle cx="${x}" cy="${y}" r="1.615" fill="${fill}" stroke="white" stroke-width=".285" style="--offset:${[121.112,165.676,210.24][i]-x}px"/>`
            ).join('')}</g>`).join('')}</g>
          </svg>
          <div class="ev-groups" role="group" aria-label="Inspect an improvement gain group">
            ${groups.map(([label])=>`<button type="button">${label}</button>`).join('')}
          </div>
        </div>
      </figure>
    </div>`;
  const groupButtons = scatter.querySelectorAll('.ev-groups button');
  function inspectGroup(index) {
    groupButtons.forEach((button,i)=>button.setAttribute('aria-pressed',String(i===index)));
    scatter.querySelectorAll('.ev-marks g').forEach((g,i)=>g.classList.toggle('ev-focus',i===index));
    scatter.querySelector('.ev-group-note').innerHTML = `<b>${groups[index][0]} · ${points[index].length} runs</b>${groups[index][1]}`;
  }
  groupButtons.forEach((button,i)=>button.onclick=()=>inspectGroup(i));
  inspectGroup(2);

  // Display the printed percentages without rounding the marginals a second time.
  const matrices = [
    {
      panel:'4b', axis:'BWT', title:'Forgetting is more frequent than negative forward transfer.',
      total:95, caption:'Of 95 transfers after a gain on the original task, <strong>32.6%</strong> showed forgetting. In <strong>12.6%</strong>, prior practice hurt the starting score on the new task, a sign of overfitting.',
      values:[10.5,25.3,8.4,15.8,22.1,5.3,6.3,4.2,2.1],
      fills:['d3adad','b6bfca','bcc0c7','bf8888','bfc6d1','d2d4d9','e3caca','f0f2f4','e8e9eb'],
      columns:['After practicing the new task, it performed worse on the original task.','Its original skill stayed at the same level after practice.','Practice on the new task also improved its original skill.'],
      initial:0
    },
    {
      panel:'4c', axis:'AG − FWT', title:'An initial advantage often shrinks during adaptation.',
      total:138, caption:'The initial lead shrank in <strong>44 of 53</strong> directions with positive forward transfer. Only <strong>8 of 138 (5.8%)</strong> combined a higher starting score with a larger gain during practice.',
      values:[31.9,0.7,5.8,7.2,23.9,10.1,2.9,2.2,15.2],
      fills:['882222','fafafb','ced1d6','dfc4c4','bac2cd','b0b5bd','efe2e2','f6f7f8','8c94a0'],
      columns:['It gained fewer percentage points during practice than a robot starting from scratch.','It gained just as many percentage points as a robot starting from scratch.','It gained more percentage points during practice than a robot starting from scratch.'],
      initial:2
    }
  ];
  const rowText = ['Prior experience helped the robot start ahead on the new task.', 'Prior experience left its starting score on the new task unchanged.', 'Prior experience put the robot behind on the new task.'];
  const signs = ['< 0','= 0','> 0'];
  const maps = document.getElementById('heatmaps');
  maps.innerHTML = `<div class="wrap ev-dual">${matrices.map((m,index)=>`
    <article>
      <div class="ev-top"><div class="ev-eyebrow">Fig. ${m.panel} · ${m.total} directions</div>${replay}</div>
      <h3 class="takeaway"><span>Takeaway ${index+2}.</span> ${m.title}</h3>
      <p>${m.caption}</p>
      <div class="ev-heat">
        <div class="ev-x-title">${m.axis} <span>· ${index?'Extra gain during practice':'Change on the original task'}</span></div>
        <div class="ev-x">${signs.map(x=>`<span>${x}</span>`).join('')}</div>
        <b class="ev-y-title">FWT · Starting advantage</b>
        <div class="ev-rows">${[...signs].reverse().map(y=>`<span>${y}</span>`).join('')}</div>
        <div class="ev-matrix" role="group" aria-label="Forward transfer versus ${m.axis}">
          ${m.values.map((value,i)=>`<button type="button" style="background:#${m.fills[i]}" aria-label="FWT ${signs[2-Math.floor(i/3)]}, ${m.axis} ${signs[i%3]}, ${value}%">${value.toFixed(1)}%</button>`).join('')}
        </div>
      </div>
      <div class="ev-readout" aria-live="polite"></div>
    </article>`).join('')}</div>`;

  const charts = [scatter.querySelector('figure'), ...maps.querySelectorAll('article')];
  charts.slice(1).forEach((chart,index)=>{
    const m=matrices[index], cells=[...chart.querySelectorAll('.ev-matrix button')];
    function inspectCell(i){
      cells.forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
      chart.querySelector('.ev-readout').innerHTML=`<b>${Math.round(m.values[i]*m.total/100)} of ${m.total} directions · ${m.values[i]}%</b>${rowText[Math.floor(i/3)]} ${m.columns[i%3]}`;
    }
    cells.forEach((button,i)=>{
      button.onpointerenter=button.onfocus=button.onclick=()=>inspectCell(i);
      button.onkeydown=event=>{
        const offset={ArrowRight:1,ArrowLeft:-1,ArrowUp:-3,ArrowDown:3}[event.key];
        if(!offset)return;
        event.preventDefault();
        cells[(i+offset+9)%9].focus();
      };
    });
    inspectCell(m.initial);
  });
  const once = new IntersectionObserver(entries=>{
    for(const {target,intersectionRatio} of entries)if(intersectionRatio>=.5){
      target.closest('article,figure').classList.add('ev-play');
      once.unobserve(target);
    }
  },{threshold:.5});
  charts.forEach(chart=>{
    const graph=chart.querySelector('.ev-matrix, .ev-graph');
    once.observe(graph);
    chart.querySelector('.ev-replay').onclick=()=>{
      once.unobserve(graph);
      chart.classList.remove('ev-play');
      void chart.offsetWidth;
      chart.classList.add('ev-play');
    };
  });
})();
