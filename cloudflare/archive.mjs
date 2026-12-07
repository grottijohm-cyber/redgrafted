const origin='https://grottijohm-cyber.github.io';
const headers={'Access-Control-Allow-Origin':origin,'Access-Control-Allow-Headers':'Authorization, Range','Access-Control-Allow-Methods':'GET, HEAD, POST, OPTIONS','Cache-Control':'private, no-store','Referrer-Policy':'no-referrer'};
const enc=new TextEncoder();
async function sign(secret,data){const k=await crypto.subtle.importKey('raw',enc.encode(secret),{name:'HMAC',hash:'SHA-256'},false,['sign']);return Array.from(new Uint8Array(await crypto.subtle.sign('HMAC',k,enc.encode(data))),v=>v.toString(16).padStart(2,'0')).join('')}
async function editFrame(req,env,reply){
 if(req.method!=='POST')return reply(null,405);
 if(!env.PASS||req.headers.get('Authorization')!=='Bearer '+env.PASS)return reply(null,401);
 if(Number(req.headers.get('content-length'))>1500000)return reply(null,413);
 let f;try{f=await req.formData()}catch{return reply(null,400)}
 const photo=f.get('input_image_0'),prompt=f.get('prompt'),w=Number(f.get('width')),h=Number(f.get('height'));
 if(!(photo instanceof Blob)||photo.type!=='image/jpeg'||photo.size>1000000||!photo.size||typeof prompt!=='string'||!prompt.trim()||prompt.length>2000||![w,h].every(n=>Number.isInteger(n)&&n>=256&&n<=1024&&n%16===0))return reply(null,400);
 const body=new FormData();body.set('input_image_0',photo,'reference.jpg');body.set('prompt',prompt);body.set('width',String(w));body.set('height',String(h));
 const form=new Response(body);
 try{const out=await env.AI.run('@cf/black-forest-labs/flux-2-klein-4b',{multipart:{body:form.body,contentType:form.headers.get('content-type')}});
 const bytes=Uint8Array.from(atob(out.image),c=>c.charCodeAt(0));if(!bytes.length)throw Error('Empty image');
 return new Response(bytes,{headers:{...headers,'Content-Type':bytes[0]===137?'image/png':bytes[0]===82?'image/webp':'image/jpeg'}})
 }catch(e){const quota=/quota|daily|limit exceeded|too many requests|429/i.test(String(e));return reply(quota?'Cloudflare usage limit reached. Try again later.':'Cloudflare could not edit this frame. Try again later.',quota?429:502)}
}
export default {async fetch(req,env){
 const u=new URL(req.url),q=u.searchParams,reply=(body,status)=>new Response(body,{status,headers});
 if(req.method==='OPTIONS')return reply(null,204);
 if(u.pathname==='/edit-frame')return editFrame(req,env,reply);
 if(!env.PASS||!['GET','HEAD'].includes(req.method))return reply(null,403);
 if(u.pathname==='/library'){
 if(req.headers.get('Authorization')!=='Bearer '+env.PASS)return reply(null,401);
 const page=await env.ARCHIVE.list({prefix:'videos/redgraft/renders/',limit:24,cursor:q.get('cursor')||undefined});
 const renders=await Promise.all(page.objects.filter(o=>o.key.endsWith('/metadata.json')).map(async o=>{
 const obj=await env.ARCHIVE.get(o.key);if(!obj)return null;const r=await obj.json();
 r.videos=await Promise.all((r.videos||[]).map(async v=>{const key='videos/'+v.key,exp=String(Math.floor(Date.now()/1000)+86400),url=new URL('/video',u);url.search=new URLSearchParams({key,exp,sig:await sign(env.PASS,exp+'\n'+key)});return {...v,archive_key:v.key,url:url.href,download_url:url.href+'&download=1'}}));return {...r,permanent:true}
 }));
 return Response.json({archive:{configured:true,renders:renders.filter(Boolean),cursor:page.truncated?page.cursor:null}},{headers});
 }
 if(u.pathname!=='/video')return reply(null,404);
 const key=q.get('key'),exp=q.get('exp');if(!key?.startsWith('videos/')||!/^\d+$/.test(exp)||Number(exp)<=Date.now()/1000||q.get('sig')!==await sign(env.PASS,exp+'\n'+key))return reply(null,403);
 const obj=req.method==='HEAD'?await env.ARCHIVE.head(key):await env.ARCHIVE.get(key,{range:req.headers});if(!obj)return reply(null,404);
 const h=new Headers(headers);h.set('Content-Type','video/mp4');h.set('Accept-Ranges','bytes');h.set('Content-Disposition',(q.has('download')?'attachment':'inline')+'; filename="'+key.split('/').pop().replace(/[^\w.-]/g,'_')+'"');
 const range=obj.range;const partial=range&&typeof range.offset==='number'&&typeof range.length==='number';if(partial)h.set('Content-Range','bytes '+range.offset+'-'+(range.offset+range.length-1)+'/'+obj.size);h.set('Content-Length',String(partial?range.length:obj.size));
 return new Response(obj.body||null,{status:partial?206:200,headers:h})
}};
