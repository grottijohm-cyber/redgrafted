// Optional edit; the original first frame stays selected until the user applies the preview.
(() => {
async function editFrame(file,prompt){
 const pass=$('archivePass')?.value.trim()||safeGet('redgraft-private-archive');if(!pass)throw Error('Enter your archive password in the Videos panel first.');
 const image=new Image(),url=URL.createObjectURL(file);
 let w,h,photo;
 try{image.src=url;await image.decode();const scale=Math.min(1,510/Math.max(image.naturalWidth,image.naturalHeight));const canvas=document.createElement('canvas');canvas.width=Math.max(1,Math.round(image.naturalWidth*scale));canvas.height=Math.max(1,Math.round(image.naturalHeight*scale));const ctx=canvas.getContext('2d');ctx.fillStyle='white';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.drawImage(image,0,0,canvas.width,canvas.height);photo=await new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',0.94));const dim=n=>Math.max(256,Math.min(1024,Math.round(64*n/Math.max(canvas.width,canvas.height))*16));w=dim(canvas.width);h=dim(canvas.height)}finally{URL.revokeObjectURL(url)}
 if(!photo)throw Error('Could not read this photo.');
 const body=new FormData();body.set('input_image_0',photo,'reference.jpg');body.set('prompt',prompt);body.set('width',String(w));body.set('height',String(h));
 const r=await fetch('https://redgraft-private-library.redgraft-archive-a5f91e.workers.dev/edit-frame',{method:'POST',body,headers:{Authorization:'Bearer '+pass},referrerPolicy:'no-referrer',signal:AbortSignal.timeout(120000)});
 if(!r.ok)throw Error(r.status===401?'Archive password rejected. Update it in Videos.':r.status===429?'Cloudflare usage limit reached. Try again later.':'Cloudflare edit failed ('+r.status+').');
 if(!r.headers.get('content-type')?.startsWith('image/'))throw Error('Cloudflare did not return an image.');return r.blob();
}
 const panel=document.createElement('details');
 panel.innerHTML='<summary>Edit first frame with Flux</summary><label>Edit instructions<textarea maxlength="2000" rows="2" placeholder="Keep the subject and framing; change the lighting to golden hour."></textarea></label><button type="button">Preview edit</button><p role="status"></p><img style="max-width:100%" hidden alt="Edited first frame preview"><button type="button" hidden>Use edited frame</button>';
 $('savedImageStatus').parentElement.after(panel);
 const [edit,apply]=panel.querySelectorAll('button'),preview=panel.querySelector('img'),status=panel.querySelector('p');
 let result=null;
 const clear=()=>{if(preview.src)URL.revokeObjectURL(preview.src);preview.removeAttribute('src');preview.hidden=apply.hidden=true;result=null};
 const source=()=>$('image').files[0]||savedImageBlob;
 edit.onclick=async()=>{clear();const file=source(),prompt=panel.querySelector('textarea').value.trim();if(!file||$('imageUrl').value.trim()||!prompt){status.textContent='Select a local photo and enter edit instructions.';return}
 edit.disabled=true;status.textContent='Editing first frame…';
 try{const blob=await editFrame(file,prompt);if(source()!==file||$('imageUrl').value.trim())throw Error('The selected photo changed. Preview the edit again.');
 result=blob;preview.src=URL.createObjectURL(blob);preview.hidden=apply.hidden=false;status.textContent='Review the edit before using it.'}
 catch(e){status.textContent=e.message}finally{edit.disabled=false}};
 apply.onclick=async()=>{if(!result)return;try{await saveLocalImage(result,'Flux edited first frame');$('image').value='';showPreview(result);clear();status.textContent='Edited first frame selected.'}catch(e){status.textContent=e.message}};
 for(const id of ['image','imageUrl','clearSavedImage'])$(id).addEventListener(id==='clearSavedImage'?'click':id==='imageUrl'?'input':'change',clear);
})();
