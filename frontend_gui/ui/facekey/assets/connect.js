(async()=>{
  const host=document.querySelector('#member-desk');
  try{
    const reply=await fetch('panel.html');
    if(!reply.ok)throw Error();
    host.innerHTML=await reply.text();
    mountFaceKey(host.querySelector('.fk-member'),async(action,args)=>{
      const reply=await fetch('api/'+action,{method:'POST',headers:{'Content-Type':'application/json','X-FaceKey':'1'},body:JSON.stringify(args)});
      if(!reply.ok)throw Error('No connected Python runtime. Open FaceKey.ipynb in Colab or start the local FaceKey server.');
      const payload=await reply.json();if(payload.error)throw Error(payload.error);return payload.result;
    });
  }catch{host.textContent='Open FaceKey.ipynb in Colab or run the local FaceKey server to verify a photo.'}
})();
