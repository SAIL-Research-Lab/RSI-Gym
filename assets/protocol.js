// Figure 3 shares the task switch and comparison timing with the transfer curves.
(() => {
  const section=document.getElementById('protocol');
  const states=[
    ['0','Initial system'],
    ['T','Source only'],
    ['K','Without transfer'],
    ['T,K','With transfer']
  ];
  section.querySelector('.protocol-figure').innerHTML=`
        <div class="transfer-tools">
          <div class="diagram-legend">
            <span><i></i>Self-improvement</span>
            <span><i></i>Evaluation</span>
          </div>
          <button type="button" class="learn-replay" aria-label="Replay cross-task transfer">
            <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 3V8H8 M3.4 8a7 7 0 1 1 .8 6"/></svg>Replay
          </button>
        </div>
        <div class="protocol-map" role="img" aria-label="From the same initial system, one run learns A followed by B. The baseline learns B directly. The two runs use equal practice budgets on B.">
          ${states.map(([sub,name])=>`<div class="system"><i>S<sub>${sub}</sub></i><b>${name}</b></div>`).join('')}
          <div class="connector across" aria-hidden="true">
            <div class="route"><span>t₁</span></div>
            <div class="route evaluation"><i></i><span>t₂</span><b>FWT</b></div>
          </div>
          <div class="connector down" aria-hidden="true">
            <div class="route"><span>t₂</span></div>
          </div>
          <div class="connector down pair" aria-hidden="true">
            <div class="route evaluation"><i></i><span>t₁</span><b>BWT</b></div>
            <div class="route"><span>t₂</span></div>
          </div>
          <div class="connector result" aria-hidden="true">
            <div class="route evaluation"><i></i><span>t₂</span><b>AG</b></div>
          </div>
        </div>
        <figcaption class="f-note">
          <span>Source task A (t₁) → Target task B (t₂)</span>
          <a href="https://arxiv.org/pdf/2612.50975#page=8" target="_blank" rel="noopener">Figure 3</a>
        </figcaption>`;
  const sideBySide=matchMedia('(min-width:961px)');
  const diagram=section.querySelector('.protocol-map');
  const plot=section.querySelector('.learn-plot');
  const replay=section.querySelector('.protocol-figure .learn-replay');
  function playDiagram(manual=false){
    observer.disconnect();
    if(!manual && matchMedia('(prefers-reduced-motion:reduce)').matches)return;
    diagram.classList.remove('playing');
    void diagram.offsetWidth;
    diagram.classList.add('playing');
  }
  const observer=new IntersectionObserver(([entry])=>{
    if(entry.intersectionRatio>=.5)playDiagram();
  },{threshold:.5});
  observer.observe(sideBySide.matches?plot:diagram);
  sideBySide.onchange=()=>{
    if(!diagram.classList.contains('playing')){
      observer.disconnect();
      observer.observe(sideBySide.matches?plot:diagram);
    }
  };
  replay.onclick=()=>{
    playDiagram(true);
    if(sideBySide.matches)section.querySelector('.learn-chart .learn-replay').click();
  };
})();
