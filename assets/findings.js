// Interactive figures from the three analyses in the manuscript.
(() => {
  const root = document.querySelector('#findings');
  const paths = [
    ['Plateau', '#9ab8eb', 'M0 220 L65 137 130 70 195 41 260 39 325 39 390 39 455 39 520 39'],
    ['Steady', '#e9f2ff', 'M0 220 L65 197 130 174 195 152 260 129 325 106 390 84 455 61 520 39'],
    ['Breakthrough', '#58d6d0', 'M0 220 L65 217 130 216 195 212 260 211 325 203 390 196 455 100 520 39'],
    ['Regression', '#ff706e', 'M0 220 L65 172 130 108 195 91 260 70 325 151 390 178 455 116 520 39']
  ];
  const metrics = [
    ['IG', 'Improvement gain', 'All four paths reach the same peak. IG measures how much of the gap to perfect performance the best version closes.'],
    ['IS', 'Improvement sustainability', 'Does more practice still help? IS measures the expected share of the total gain captured by a random budget extension.'],
    ['EI', 'Evolution instability', 'The shaded region marks a setback. EI weights the shortfall from the best score so far by the budget each update consumes.']
  ];
  function options(id, label, names, initial=0) {
    return `<div class="f-options" id="${id}" role="group" aria-label="${label}">${names.map((text,i)=>
      `<button type="button" data-key="${i}" aria-pressed="${i===initial}">${text}</button>`).join('')}</div>`;
  }
  root.innerHTML=`
    <section id="dynamics" aria-labelledby="f-dyn">
      <div class="wrap f-columns">
        <div class="f-copy">
          <div class="f-index">03 / Improvement dynamics</div>
          <h2 id="f-dyn">Same finish,<br>different paths.</h2>
          <p>Two robots can make the same overall gain. One improves steadily. The other loses ground before it recovers.</p>
          <div class="f-stat">66.7<span>%</span></div>
          <p>54 of 81 trajectories with multiple updates had at least one drop in performance.</p>
        </div>
        <div class="f-chart">
          <div class="f-key">${paths.map(([name,color])=>`<span style="--swatch:${color}">${name}</span>`).join('')}</div>
          <svg viewBox="0 0 567 345" role="img" aria-label="Four patterns with the same starting and final score. One path falls below its earlier peak, then recovers.">
            <text x="0" y="18">Success rate</text>
            <g transform="translate(23 24)">
              ${[39,84,129,174,220].map(y=>`<path class="f-grid" d="M0 ${y}h520"/>`).join('')}
              <path class="f-loss" d="M260 70H494L455 116 390 178 325 151Z"/>
              <path class="f-high" d="M260 70H494"/>
              ${paths.map(([name,color,d],i)=>`<path class="f-stroke f-curve f-c${i}" pathLength="1" d="${d}" stroke="${color}"/>`).join('')}
              <circle cy="220" r="6" fill="white"/><circle class="f-late" cx="520" cy="39" r="6" fill="white"/>
              ${[0,25,50,75,100].map((v,i)=>`<text text-anchor="middle" x="${i*130}" y="256">${v}%</text>`).join('')}
              <text text-anchor="middle" x="260" y="301">Budget used</text>
            </g>
          </svg>
          <div class="f-explanation">
            ${options('f-metric','Measure',metrics.map(([key])=>key),2)}
            <p aria-live="polite" id="f-definition"></p>
          </div>
        </div>
      </div>
    </section>
    <section id="transfer" aria-labelledby="f-tr">
      <div class="wrap">
        <div class="f-columns">
          <div class="f-copy">
            <div class="f-index">04 / Cross-task transfer</div>
            <h2 id="f-tr">Does a head start last?</h2>
            <p>After practicing task A, a robot tries task B. Compare its success rate with a robot that starts directly on B.</p>
            <p id="f-verdict" aria-live="polite"></p>
            <div id="f-retention" aria-live="polite"></div>
          </div>
          <div class="f-chart">
            <div class="f-controls"><strong>ASPIRE · LIBERO-PRO</strong>${options('f-model','Language model',['DeepSeek','Claude'])}</div>
            <div class="f-key"><span style="--swatch:var(--accent)">After task A</span><span style="--swatch:var(--ink)">From scratch</span></div>
            <div id="f-slope"></div>
            <div class="f-note" id="f-source"></div>
          </div>
        </div>
        <div class="f-foot">
          <div>
            <h3>What happens to the original skill?</h3>
            <p>In 95 directions where the robot improved on task A, forgetting was more common than signs of overfitting.</p>
            ${[['Forgetting',32.6],['Overfitting',12.6]].map(([label,n])=>
              `<div class="f-bar">${label}<div><i style="width:${n}%"></i></div><b>${n}%</b></div>`).join('')}
          </div>
          <div>
            <h3>When does prior practice help twice?</h3>
            <p>In just 8 of 138 directions (5.8%), prior experience gave a higher starting score <em>and</em> a larger gain during practice.</p>
            <div class="f-dots" aria-hidden="true">${'<i></i>'.repeat(138)}</div>
          </div>
        </div>
      </div>
    </section>
    <section id="cost" aria-labelledby="f-cost">
      <div class="wrap f-columns">
        <div class="f-copy">
          <div class="f-index">05 / Cost–performance</div>
          <h2 id="f-cost">What changes at deployment?</h2>
          <p>Agents that reason on every run keep spending tokens. A robot that reuses a generated program can run it again without another model call.</p>
          ${options('f-budget','Cost measure',['Robot steps','10 runs','100 runs'])}
          <div class="f-readout" aria-live="polite"></div>
        </div>
        <div class="f-chart">
          <div class="f-controls">${options('f-bench','Benchmark',['LIBERO-PRO','RoboDojo'])}<span class="f-frontier">Pareto frontier</span></div>
          <div id="f-scatter"></div>
          <div class="f-key"><span style="--swatch:#204875">Code as Policy</span><span style="--swatch:#167e80">Agent as Policy</span><span style="--swatch:#8567b1">Hybrid</span></div>
          <div class="f-point" aria-live="polite"></div>
          <p class="f-note">Each point represents a method and model on shared tasks. Costs use a log scale. Values are read from the paper’s Pareto plots.</p>
        </div>
      </div>
    </section>`;

  choices('f-metric',i=>{
    root.querySelector('#dynamics').dataset.metric=metrics[i][0];
    root.querySelector('#f-definition').innerHTML=`<b>${metrics[i][1]}.</b> ${metrics[i][2]}`;
  });
  root.querySelector('#f-metric [aria-pressed=true]').click();

  // Table of transfer effects, ASPIRE on LIBERO-PRO, averaged over eight directions.
  choices('f-model',key=>{
    const i=Number(key);
    const [,model,,[from,to,prior,final,back,lead,gap,,bwt]]=gym.results.libero.find(([method,name])=>
      method==='ASPIRE' && name.startsWith(i?'Claude':'DeepSeek'));
    const summary=i
      ? `The ${lead.toFixed(1)}-point lead disappears. Both groups finish at ${final.toFixed(1)}% success.`
      : `The robot with prior experience starts ${lead.toFixed(1)} points ahead and finishes ${Math.abs(gap).toFixed(1)} points behind.`;
    const y=value=>45+2.22*(100-value);
    root.querySelector('#f-verdict').textContent=summary;
    root.querySelector('#f-retention').innerHTML=`
      <div>Return to task A after practicing B</div>
      <strong>${to.toFixed(1)}% <span>→</span> ${back.toFixed(1)}%</strong>
      <small>${bwt===0?'No change':Math.abs(bwt).toFixed(1)+' points lost'}</small>`;
    root.querySelector('#f-source').textContent=model+' · Mean success across eight transfer directions';
    root.querySelector('#f-slope').innerHTML=`
      <svg viewBox="0 0 567 338" role="img" aria-label="After task A, success changes from ${prior}% to ${final}%. From scratch it changes from ${from}% to ${to}%.">
        ${[0,25,50,75,100].map(n=>`<path class="f-grid" d="M86 ${y(n)}H481"/>`).join('')}
        ${[[from,to,'var(--ink)'],[prior,final,'var(--accent)']].map(([a,b,color],j)=>`
          <path class="f-stroke" stroke="${color}" pathLength="1" d="M86 ${y(a)}L481 ${y(b)}"/>
          <circle cx="86" cy="${y(a)}" r="6" fill="${color}"/>
          <text class="f-value" x="72" y="${y(a)+6}" text-anchor="end" style="fill:${color}">${a.toFixed(1)}%</text>
          ${i&&j?'':`<g class="f-late"><circle cx="481" cy="${y(b)}" r="6" fill="${color}"/>
          <text class="f-value" x="495" y="${y(b)+6}" style="fill:${color}">${b.toFixed(1)}%</text></g>`}`).join('')}
        <text text-anchor="middle" x="86" y="316">Start of B</text>
        <text text-anchor="middle" x="481" y="316">After practice</text>
      </svg>`;
  });

  root.querySelector('#f-model [aria-pressed=true]').click();

  // Digitized marker centers in Pareto-Logos.pdf. Costs: thousand steps, then million tokens.
  // Each column's frontier uses the highlighted points from the corresponding PDF panel.
  const points=[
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
  const frontiers=[[[5,4,6,0],[3,0],[3,0]],[[5,11,7],[5,7],[1,7]]];
  let bench=0, budget=0;
  function drawPareto(move=false){
    const data=points[bench], frontier=frontiers[bench][budget];
    const ticks=budget?[5,10,30,100,300,1000]:[.3,1,3,10,30,100];
    const x=n=>58+478*Math.log(n/ticks[0])/Math.log(ticks.at(-1)/ticks[0]);
    const y=n=>42+(100-n)*3;
    const label=budget?`Training + ${budget===1?10:100} runs (M tokens)`:'Physical steps (thousands)';
    const unit=budget?'M tokens':'k steps';
    const palette={ASPIRE:'#204875', HarnessPAI:'#204875', Zetta:'#8567b1', ESI:'#8567b1'};
    const details=data.map(row=>`${row[0]} · ${row[1]}   /   ${row[2]}% success · ≈${+row[budget+3].toPrecision(3)}${unit}`);
    const scatter=root.querySelector('#f-scatter');
    const before=move && !matchMedia('(prefers-reduced-motion: reduce)').matches
      ? [...scatter.querySelectorAll('.f-marker')].map(g=>g.transform.baseVal[0].matrix.e) : null;
    const pos=data.map(row=>[x(row[budget+3]),y(row[2])]);
    scatter.innerHTML=`<svg viewBox="0 0 567 367" role="group" aria-label="Final success by ${label}">
      <text x="0" y="15">Final success (%)</text>
      ${[20,40,60,80,100].map(n=>`<text text-anchor="end" x="40" y="${y(n)+6}">${n}</text><path class="f-grid" d="M58 ${y(n)}H536"/>`).join('')}
      ${ticks.map(n=>`<text text-anchor="middle" x="${x(n)}" y="313">${n}</text>`).join('')}
      <text text-anchor="middle" x="295" y="355">${label}</text>
      <path d="M${frontier.map(n=>pos[n].join(' ')).join('L')}" class="f-stroke f-envelope" pathLength="1" stroke="var(--accent)"/>
      ${data.map(([name],k)=>`<g class="f-marker" transform="translate(${pos[k]})" role="button" tabindex="0" aria-label="${details[k]}">
        <circle r="15" fill="transparent"/>${frontier.includes(k)?'<circle r="12" fill="none" stroke="var(--accent)" stroke-width="2"/>':''}
        <circle r="7.2" stroke="white" stroke-width="2" fill="${palette[name]||'#167e80'}"/></g>`).join('')}
    </svg>`;
    const markers=scatter.querySelectorAll('.f-marker');
    let active=frontier[0];
    root.querySelector('.f-point').textContent=details[active];
    markers.forEach((marker,k)=>{
      if(before){
        marker.animate([before[k],pos[k][0]].map(x=>({transform:`translate(${x}px,${pos[k][1]}px)`})),{duration:450,easing:'ease-out'});
      }
      marker.onfocus=marker.onpointerenter=marker.onclick=()=>{
        markers[active].classList.remove('f-active');
        marker.classList.add('f-active');
        active=k;
        root.querySelector('.f-point').textContent=details[k];
      };
      marker.onkeydown=e=>{
        if(e.key==='Enter'||e.key===' '){e.preventDefault();marker.onclick();}
      };
    });
    markers[active].classList.add('f-active');
    root.querySelector('.f-readout').innerHTML=`<div class="f-stat">${['71.4','25.0','0'][budget]}<span>%</span></div>
      <p>Agent as Policy accounts for ${['5 of 7','1 of 4','0 of 4'][budget]} frontier configurations across both benchmarks, ranked by ${['physical steps','tokens after 10 runs','tokens after 100 runs'][budget]}.</p>`;
  }
  choices('f-budget',key=>{budget=Number(key);drawPareto(true);});
  choices('f-bench',key=>{bench=Number(key);drawPareto();});
  drawPareto();

  const entrance=new IntersectionObserver(entries=>{
    for(const {target,isIntersecting} of entries)if(isIntersecting){
      target.classList.add('f-visible');
      entrance.unobserve(target);
    }
  },{threshold:.15});
  root.querySelectorAll('.f-chart,.f-foot').forEach(el=>entrance.observe(el));
})();
