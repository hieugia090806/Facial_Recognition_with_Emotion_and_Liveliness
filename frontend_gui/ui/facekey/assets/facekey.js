const el=id=>document.getElementById(id);
for(const device of document.querySelectorAll('.device'))device.innerHTML='<div class="mount"></div><div class="trigger"></div><div class="bodycam"><div class="optic"><div class="lens"></div><div class="lid"></div></div><span class="led"></span><span class="badge">FaceKey</span></div>';
const study=document.querySelector('.studycam'),reel=el('sequence'),motion=matchMedia('(prefers-reduced-motion:reduce)');
let queued=false;
function draw(){queued=false;const p=motion.matches?1:Math.max(0,Math.min(1,-reel.getBoundingClientRect().top/Math.max(1,reel.offsetHeight-innerHeight)));study.style.setProperty('--open',String(p));reel.querySelector('progress').value=p;reel.querySelector('output').value=p<.05?'Closed':p>.95?'Ready':'Opening'}
function queue(){if(!queued){queued=true;requestAnimationFrame(draw)}}
addEventListener('scroll',queue,{passive:true});addEventListener('resize',queue);motion.addEventListener('change',queue);draw();

const feed=el('feed'),still=el('still'),camera=el('webcam'),portrait=el('portrait');
let open=false,stream=null,version=0,waiting=false,captured=false,scenario='regular';
function paint(){
 const guest=scenario==='guest',color=guest?'#ed9e7c':'#b4c6fd',hair=guest?'M77 85 Q64 30 120 34 Q166 28 168 83 L151 68 Q90 76 77 85':'M70 145 Q55 34 113 32 Q180 24 171 145 L151 132 L150 76 Q120 81 88 65 L88 133Z';
 portrait.innerHTML='<svg viewBox="0 0 240 180" role="presentation"><rect width="240" height="180" fill="#273244"/><circle cx="120" cy="86" r="69" fill="#36465b"/><path d="M45 185 Q52 133 120 133 Q186 134 196 185" fill="'+color+'"/><rect x="108" y="103" width="24" height="40" rx="10" fill="#bc8869"/><ellipse cx="120" cy="87" rx="38" ry="45" fill="#ddb397"/><path d="'+hair+'" fill="#26292e"/><g fill="#26292e"><circle cx="105" cy="88" r="2.5"/><circle cx="135" cy="88" r="2.5"/></g><path d="M113 109 Q120 114 129 108" fill="none" stroke="#754d42" stroke-width="2"/><path d="M64 50V34H81 M159 34H176V50 M64 120V136H81 M159 136H176V120" stroke="#d9efa6" fill="none" stroke-width="2"/></svg>';
}
function release(){version++;waiting=false;stream?.getTracks().forEach(t=>t.stop());stream=null;feed.srcObject=null;captured=false;still.width=still.height=0}
function render(){
 el('shutter').textContent=open?'Close shutter':'Open shutter';el('shutter').setAttribute('aria-pressed',String(open));document.querySelector('.mini').style.setProperty('--open',open?'1':'0');
 el('closed').hidden=open;portrait.hidden=!open||!!stream;feed.hidden=!open||!stream||captured;still.hidden=!captured||!stream;el('frameLabel').hidden=!open;el('frameLabel').textContent=stream?(captured?'Captured frame':'Local camera'):(captured?'Captured sample':'Illustrated sample');
 el('capture').disabled=!open||waiting;camera.disabled=waiting;camera.hidden=!!stream;el('sample').hidden=!stream&&!waiting;
 camera.textContent=waiting?'Requesting camera…':'Enable my camera';paint();
}
function ready(){captured=false;el('result').textContent=open?'Ready to capture':'Waiting for shutter';render()}
el('shutter').onclick=()=>{open=!open;if(!open){release();el('notice').textContent='Shutter closed. Camera is off.'}ready()};
document.querySelectorAll('[name=scenario]').forEach(r=>r.onchange=()=>{scenario=r.value;ready()});
el('sample').onclick=()=>{release();open=true;el('notice').textContent='Using an illustrated sample.';ready()};
camera.onclick=async()=>{
 release();const ticket=version;open=true;waiting=true;ready();el('notice').textContent='Waiting for camera permission…';
 try{
 const input=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user'},audio:false});
 if(ticket!==version){input.getTracks().forEach(t=>t.stop());return}
 stream=input;feed.srcObject=input;await feed.play();if(ticket!==version)return;
 input.getVideoTracks()[0].onended=()=>{if(ticket===version){release();el('notice').textContent='Camera disconnected. Sample selected.';ready()}};
 waiting=false;el('notice').textContent='Local preview. Capture freezes one frame in this tab.';ready();
 }catch(e){if(ticket!==version)return;release();el('notice').textContent=(e.name==='NotAllowedError'?'Camera permission denied.':'Camera unavailable.')+' You can still capture the sample.';ready()}
};
el('capture').onclick=()=>{
 if(!open||waiting)return;
 if(stream){if(feed.readyState<2){el('notice').textContent='Camera warming up. Try capture again.';return}still.width=feed.videoWidth;still.height=feed.videoHeight;still.getContext('2d').drawImage(feed,0,0)}
 captured=true;el('result').textContent=scenario==='regular'?'Welcome back, Maya':'Unknown face';render();
};
function shut(){release();open=false;el('notice').textContent='Camera is off. Frames stay in this tab.';ready()}
addEventListener('pagehide',shut);document.addEventListener('visibilitychange',()=>{if(document.hidden&&(stream||waiting))shut()});ready();
const dialog=document.querySelector('dialog'),confirm=el('confirm');
document.querySelectorAll('.order').forEach(b=>b.onclick=()=>{el('title').textContent='FaceKey FK—01';el('orderCopy').textContent='One graphite desk camera. $68. This is a demo. No payment or shipping details are collected.';confirm.textContent='Place demo order ↗';confirm.dataset.done='';dialog.showModal()});
confirm.onclick=()=>{if(confirm.dataset.done){dialog.close();return}el('title').textContent='Demo complete.';el('orderCopy').textContent='Your FaceKey demo order is complete. No charge or shipment.';confirm.dataset.done='1';confirm.textContent='Done'};
dialog.querySelector('.close').onclick=()=>dialog.close();
