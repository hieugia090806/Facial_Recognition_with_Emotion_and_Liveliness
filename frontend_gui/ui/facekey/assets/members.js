function mountFaceKey(root, call) {
  const q=s=>root.querySelector(s), video=q('video'), canvas=q('canvas'), form=q('form'), status=q('[data-status]');
  let frame=null, image=null, stream=null, epoch=0, pending=false, busy=false, eligible=false;
  function stop(){stream?.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;pending=false;}
  function draw(){
    video.hidden=!stream;canvas.hidden=!image||!!stream;q('[data-empty]').hidden=!!image||!!stream;
    q('[data-camera]').hidden=!!stream||pending;q('[data-stop]').hidden=!stream&&!pending;q('[data-snap]').hidden=!stream;
    q('[data-verify]').disabled=!frame||busy||!!stream||pending;form.hidden=!eligible;
    for(const el of root.querySelectorAll('input,button:not([data-verify])'))el.disabled=busy;
  }
  function reset(){++epoch;stop();frame=image=null;eligible=false;form.reset();q('dl').replaceChildren();canvas.width=canvas.height=1;draw();}
  async function present(data,ticket){
    const img=new Image();img.src=data;await img.decode();if(ticket!==epoch)return;
    image=img;frame=data;canvas.width=img.width;canvas.height=img.height;canvas.getContext('2d').drawImage(img,0,0);
    status.textContent='Ready to verify.';draw();
  }
  q('[data-camera]').onclick=async()=>{
    reset();const ticket=epoch;pending=true;draw();status.textContent='Waiting for camera access…';
    try{const input=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user'},audio:false});
      if(ticket!==epoch){input.getTracks().forEach(t=>t.stop());return}
      stream=input;pending=false;video.srcObject=input;draw();await video.play();if(ticket===epoch)status.textContent='Capture when ready.';
    }catch{if(ticket===epoch){reset();status.textContent='Camera unavailable. Allow access or upload an image.'}}
  };
  q('[data-stop]').onclick=()=>{reset();status.textContent='Webcam stopped.'};
  q('[data-snap]').onclick=async()=>{try{const data=faceKeyFrame(video,video.videoWidth,video.videoHeight);stop();await present(data,epoch)}catch(e){status.textContent=e.message}};
  q('[data-file]').onchange=async e=>{const file=e.target.files[0];e.target.value='';if(!file)return;reset();const ticket=epoch;
    try{await present(await faceKeyImage(file),ticket)}catch{if(ticket===epoch)status.textContent='Unable to read that image. Choose another.'}};
  function add(label,value){if(value==null||value==='')return;const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=label;dd.textContent=String(value);q('dl').append(dt,dd);}
  function show(r){
    status.textContent=r.status;q('dl').replaceChildren();eligible=r.status==='NOT FOUND';
    if(r.status==='VERIFIED'){add('Member ID',r.match?.identity_id);add('Name',r.match?.name);add('Member status',r.match?.member_status)}
    if(['VERIFIED','NOT FOUND'].includes(r.status)){add('Emotion',r.emotion?.display||r.emotion?.label||'Unavailable');if(Number.isFinite(r.match?.score))add('Match score',r.match.score.toFixed(3))}
    if(r.status==='SPOOF'&&Number.isFinite(r.liveness?.real_score))add('Liveness score',r.liveness.real_score.toFixed(3));
    if(image){const ctx=canvas.getContext('2d');ctx.drawImage(image,0,0);
      if(r.box){const {x,y,w,h}=r.box;ctx.save();ctx.strokeStyle='#ceff73';ctx.lineWidth=3;ctx.strokeRect(x,y,w,h);
        const label=r.status==='VERIFIED' ? r.match?.name || r.status : r.status;
        ctx.font='bold 16px sans-serif';const top=Math.max(0,y-23);
        ctx.fillStyle='#14241c';ctx.fillRect(x,top,ctx.measureText(label).width+12,23);
        ctx.fillStyle='white';ctx.fillText(label,x+6,top+17);ctx.restore()}}
    add('Member ID',r.identity_id);add('Name',r.name);add('Registration',r.message);draw();
  }
  async function submit(action){
    if(busy||!frame)return;busy=true;draw();status.textContent=action==='verify'?'Verifying…':'Registering…';
    try{
      let args=[frame];
      if(action==='enroll'){
        const name=form.elements.member.value.trim(), files=[...q('[data-more]').files];
        if(!name||files.length>4)throw Error('Enter a name and add at most four extra photos.');
        args=[name,[frame,...await Promise.all(files.map(faceKeyImage))]];
      }else eligible=false;
      const r=await call(action,args);show(r);
      if(r.status==='ENROLL FAILED')eligible=true;
    }catch(e){status.textContent=e.message||'Request failed.'}
    finally{busy=false;draw();if(eligible)form.elements.member.focus()}
  }
  q('[data-verify]').onclick=()=>submit('verify');form.onsubmit=e=>{e.preventDefault();if(eligible)submit('enroll')};
  addEventListener('pagehide',()=>{++epoch;stop()});draw();
}
