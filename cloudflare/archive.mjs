const origin='https://grottijohm-cyber.github.io';
const headers={'Access-Control-Allow-Origin':origin,'Access-Control-Allow-Headers':'Authorization, Range','Access-Control-Allow-Methods':'GET, HEAD, OPTIONS','Cache-Control':'private, no-store','Referrer-Policy':'no-referrer'};
const enc=new TextEncoder();
async function sign(secret,data){const k=await crypto.subtle.importKey('raw',enc.encode(secret),{name:'HMAC',hash:'SHA-256'},false,['sign']);return Array.from(new Uint8Array(await crypto.subtle.sign('HMAC',k,enc.encode(data))),v=>v.toString(16).padStart(2,'0')).join('')}
export default {async fetch(req,env){
 const u=new URL(req.url),q=u.searchParams,reply=(body,status)=>new Response(body,{status,headers});
 if(req.method==='OPTIONS')return reply(null,204);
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
