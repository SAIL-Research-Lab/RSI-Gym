// Two-link inverse kinematics in the rotating shoulder plane. Coordinates use Y up.
(()=>{
  const T=THREE, host=document.getElementById('robot');
  const canvas=document.createElement('canvas');
  canvas.style.cssText='display:block;width:100%;height:100%;object-fit:contain';
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  let lastStep;
  function updateStep(t){
    const detail=t<1.48?'attempt':t<2.32?'error':t<3.91?'update':t<6.51?'retry':'success';
    if(lastStep!==detail){
      lastStep=detail;
      window.dispatchEvent(new CustomEvent('robotstep',{detail}));
    }
  }
  const gl=!reduced.matches&&canvas.getContext('webgl2',{antialias:true,alpha:false});
  if(!gl){
    // The local movie is a 30 fps render of this same scene.
    const movie=document.createElement('video');
    movie.poster='assets/robot.webp';
    movie.style.cssText=canvas.style.cssText;
    host.append(movie);
    if(reduced.matches){updateStep(8);return;}
    movie.muted=movie.playsInline=true;
    movie.src='assets/robot.mp4';
    movie.ontimeupdate=()=>updateStep(movie.currentTime);
    window.robotReplay=()=>{
      movie.currentTime=0;
      movie.play().catch(()=>updateStep(8));
    };
    window.robotReplay();
    return;
  }
  host.append(canvas);
  const renderer=new T.WebGLRenderer({canvas,context:gl});
  renderer.setSize(1536,768,false);
  renderer.shadowMap.enabled=true;
  renderer.shadowMap.type=T.PCFSoftShadowMap;
  const scene=new T.Scene();
  scene.background=new T.Color(0xffffff);
  const camera=new T.OrthographicCamera(-5.4,5.4,2.7,-2.7,.1,60);
  camera.position.set(2,5.6,20);
  camera.lookAt(0,2.11,0);

  const group=(parent,x=0,y=0,z=0)=>{
    const node=new T.Group();
    node.position.set(x,y,z);
    parent.add(node);
    return node;
  };
  function part(parent,geometry,material,x=0,y=0,z=0){
    const mesh=new T.Mesh(geometry,material);
    mesh.position.set(x,y,z);
    mesh.castShadow=mesh.receiveShadow=true;
    parent.add(mesh);
    return mesh;
  }
  function shell(parent,mat,profile){
    return part(parent,new T.LatheGeometry(profile.map(([y,r])=>new T.Vector2(r,y)),64),mat);
  }
  const metal=(color,roughness=.38,metalness=.12)=>new T.MeshStandardMaterial({color,roughness,metalness});
  const ivory=metal(0xe5e6e5,.3), pearl=metal(0xf3f2ef,.26);
  const navy=metal(0x263649,.36), graphite=metal(0x101928), steel=metal(0x9ca9b4,.28,.52);
  const red=metal(0xce1229,.38,.04);
  const boltGeometry=new T.CylinderGeometry(.027,.027,.015,6);
  function disk(parent,material,y,r,h,x=0,z=0){
    return part(parent,new T.CylinderGeometry(r,r,h,64),material,x,y,z);
  }
  function bolts(parent,y,r,count){
    for(let i=0;i<count;i++){
      const a=(i+.5)*Math.PI*2/count;
      const x=r*Math.cos(a), z=r*Math.sin(a);
      disk(parent,steel,y,.043,.009,x,z);
      part(parent,boltGeometry,graphite,x,y+.002,z);
    }
  }
  // Bevels on the letter blocks and the gripper catch the overhead softbox.
  function box(parent,material,x,y,z,w,h,d,r){
    const geometry=new T.BoxGeometry(2,2,2,9,9,9);
    const {position,normal}=geometry.attributes;
    const p=new T.Vector3(),q=new T.Vector3();
    const max=new T.Vector3(w/2-r,h/2-r,d/2-r);
    for(let i=0;i<position.count;i++){
      p.fromBufferAttribute(position,i);
      q.copy(p).multiplyScalar(9).clampScalar(-1,1);
      p.multiplyScalar(9).sub(q).normalize();
      q.multiply(max).addScaledVector(p,r);
      normal.setXYZ(i,p.x,p.y,p.z);
      position.setXYZ(i,q.x,q.y,q.z);
    }
    return part(parent,geometry,material,x,y,z);
  }
  const key=new T.DirectionalLight(0xfff5e9,2.15);
  key.position.set(-3,9,5);
  key.castShadow=true;key.shadow.mapSize.set(1536,1536);
  Object.assign(key.shadow.camera,{left:-6,right:6,bottom:-5,top:6,near:.5,far:22});
  key.shadow.normalBias=.017;
  scene.add(key,new T.HemisphereLight(0xf0f6ff,0xe0e8f4,1.37));
  const rim=new T.DirectionalLight(0xcddfff,2.8);
  rim.position.set(4,3,-5);
  scene.add(rim);
  const ground=part(scene,new T.PlaneGeometry(20,20),new T.ShadowMaterial({opacity:.034}));
  ground.rotation.x=-Math.PI/2;
  ground.castShadow=false;
  const shade=document.createElement('canvas');
  shade.width=shade.height=256;
  const ctx=shade.getContext('2d'),grad=ctx.createRadialGradient(128,128,0,128,128,128);
  for(const [t,a] of [[0,.92],[.28,.59],[.50,.22],[.75,.04],[1,0]])grad.addColorStop(t,'rgba(22,41,68,'+a+')');
  ctx.fillStyle=grad;ctx.fillRect(0,0,256,256);
  const shadeMap=new T.CanvasTexture(shade);
  function shadow(x,z,w,d,opacity){
    const mark=part(scene,new T.PlaneGeometry(w,d),new T.MeshBasicMaterial({map:shadeMap,transparent:true,opacity,depthWrite:false}),x,.003,z);
    mark.rotation.x=-Math.PI/2;
    mark.castShadow=false;
    return mark;
  }
  shadow(3.46,-.5,4.5,3.8,.55);
  shadow(3.46,-.5,2.7,2.5,.76);
  shadow(-.3,-.3,10,4,.13);
  const pedestal=group(scene,3.46,0,-.50);
  disk(pedestal,graphite,.046,.833,.085);
  shell(pedestal,ivory,[[.07,0],[.07,.845],[.095,.885],[.212,.885],[.24,.864],[.251,.79],[.251,0]]);
  bolts(pedestal,.253,.77,8);
  disk(pedestal,steel,.27,.668,.076);
  disk(pedestal,graphite,.326,.63,.063);
  shell(pedestal,pearl,[[.345,0],[.345,.63],[.39,.652],[.52,.624],[.68,.477],[1.04,.391],[1.05,0]]);

  const swivel=group(pedestal,0,1.045);
  const upper=group(swivel),fore=group(swivel),wrist=group(swivel);
  function joint(parent,r){
    const axle=group(parent);
    axle.rotation.x=Math.PI/2;
    axle.scale.setScalar(r);
    shell(axle,ivory,[[-.91,0],[-.91,.71],[-.87,.84],[-.8,.93],[-.65,.99],[-.45,1],[.54,1],[.72,.96],[.83,.86],[.88,.72],[.88,0]]);
    disk(axle,graphite,.896,.732,.06);
    disk(axle,steel,.93,.703,.02);
    disk(axle,navy,.947,.682,.026);
    bolts(axle,.963,.56,6);
    disk(axle,graphite,.966,.443,.018);
    disk(axle,navy,.98,.426,.018);
    disk(axle,graphite,-.917,.7,.04);
  }
  const L=3.06, M=3.38;
  joint(swivel,.596);
  shell(upper,ivory,[[.16,.55],[.31,.54],[.58,.473],[.85,.42],[1.2,.397],[2.12,.383],[2.35,.395],[2.43,.404],[2.44,0]]);
  disk(upper,steel,2.44,.407,.06);
  disk(upper,navy,2.59,.416,.248);
  for(let i=0;i<4;i++)disk(upper,graphite,2.50+i*.055,.421,.02);
  joint(fore,.53);
  shell(fore,pearl,[[.185,.473],[.58,.395],[.9,.35],[1.4,.34],[2.25,.314],[2.56,.336],[2.63,.34]]);
  disk(fore,steel,2.65,.347,.065);
  disk(fore,navy,2.8,.351,.24);
  for(let i=0;i<4;i++)disk(fore,graphite,2.719+i*.055,.357,.019);
  disk(fore,ivory,2.985,.349,.145);
  joint(wrist,.421);
  const hand=group(scene);
  disk(hand,ivory,-.36,.343,.22);
  disk(hand,graphite,-.49,.344,.07);
  disk(hand,steel,-.56,.35,.07);
  box(hand,ivory,0,-.736,0,1.37,.35,.615,.08);
  box(hand,navy,0,-.937,0,1.33,.11,.49,.03);
  box(hand,graphite,0,-.74,.307,.49,.115,.025,.019);
  const led=new T.MeshBasicMaterial({color:0x8bbcff});
  box(hand,led,0,-.74,.323,.28,.032,.016,.006);
  const jaws=[-1,1].map(sign=>{
    const jaw=group(hand);
    box(jaw,graphite,0,-1.256,0,.094,.587,.31,.024);
    box(jaw,navy,0,-1.011,0,.196,.167,.392,.025);
    box(jaw,steel,-sign*.053,-1.42,0,.022,.217,.278,.01);
    disk(jaw,steel,-1.109,.034,.016,0,.156).rotation.x=Math.PI/2;
    return jaw;
  });

  const side=1.09, row=.55, height=side/2, target=-1.63;
  const guide=group(scene,target,height,row);
  const edges=new T.EdgesGeometry(new T.BoxGeometry(side,side,side));
  const wire=new T.LineSegments(edges,new T.LineDashedMaterial({
    color:0xd42a3a,transparent:true,dashSize:.055,gapSize:.04
  }));
  wire.computeLineDistances();
  guide.add(wire);
  const blocks=[...'RSI'].map((letter,index)=>{
    const x=target+(index-2)*1.242, node=group(scene,x,height,row);
    box(node,red,0,0,0,side,side,side,.079);
    const label=document.createElement('canvas');
    label.width=label.height=512;
    const ink=label.getContext('2d');
    ink.fillStyle='#fff';
    ink.font='900 445px Arial, sans-serif';
    ink.textAlign='center';
    ink.fillText(letter,256,415);
    if(index===2){ink.fillRect(154,98,204,57);ink.fillRect(154,358,204,57);}
    const face=part(node,new T.PlaneGeometry(side*.97,side*.97),new T.MeshBasicMaterial({map:new T.CanvasTexture(label),transparent:true}),0,0,height+.002);
    face.castShadow=false;
    const ao=shadow(x,row,2.5,2.4,.64);
    return {node,ao};
  });

  // The last block misses the registration mark, then gets picked up and realigned.
  const {node:cube,ao}=blocks[2];
  const miss=-.61;
  let frame;
  function render(t){
    function ease(a,b){
      const k=T.MathUtils.clamp((t-a)/(b-a),0,1);
      return k*k*(3-2*k);
    }
    updateStep(t);
    const move=ease(4.98,6.03);
    wire.material.opacity=(.28+.50*ease(1.48,2.16))*(1-ease(6.05,6.46));
    const lift=.87*(1-ease(.14,1.43))+.63*(ease(4.61,5.26)-ease(5.89,6.5));
    const x=miss-.38*(1-ease(.06,1.19))+(target-miss)*move;
    const z=row+.54*(1-move);
    const rotation=-.32*ease(.21,1.28)*(1-move);
    cube.position.set(x,height+lift,z);
    cube.rotation.y=rotation;
    ao.position.set(x,.003,z);
    ao.material.opacity=.64/(1+lift*4);
    const retreat=.67*(ease(1.72,2.31)-ease(3.85,4.41))+.69*ease(6.8,7.54);
    hand.position.set(x+.68*ease(7.21,7.96),height+lift+1.749+retreat,z);
    hand.rotation.y=rotation;
    // The adjacent S block leaves only .152 units of clearance until the jaws lift.
    const open=.118*(ease(1.43,1.67)-ease(4.34,4.57))+.028*ease(6.53,6.76)+.067*ease(7.32,7.79);
    jaws.forEach((jaw,i)=>jaw.position.x=(i?1:-1)*(height+.064+open));
    led.color.set(lastStep==='error'?0xff304a:lastStep==='success'?0x23f5b4:0x8bbcff);

    const dx=pedestal.position.x-hand.position.x, dz=hand.position.z-pedestal.position.z;
    const d=Math.hypot(dx,dz), h=hand.position.y-swivel.position.y;
    const reach=Math.hypot(d,h);
    const a=Math.atan2(h,d)+Math.acos((L*L+reach*reach-M*M)/(2*L*reach));
    const ex=L*Math.cos(a), ey=L*Math.sin(a);
    swivel.rotation.y=Math.atan2(dz,dx);
    upper.rotation.z=Math.PI/2-a;
    fore.position.set(-ex,ey,0);
    fore.rotation.z=Math.PI/2-Math.atan2(h-ey,d-ex);
    wrist.position.set(-d,h,0);
    renderer.render(scene,camera);
  }
  window.robotReplay=()=>{
    cancelAnimationFrame(frame);
    const start=performance.now();
    function animate(now){
      const t=reduced.matches?8:(now-start)/1000;
      render(t);
      if(t<8)frame=requestAnimationFrame(animate);
    }
    frame=requestAnimationFrame(animate);
  };
  window.robotReplay();
})();
