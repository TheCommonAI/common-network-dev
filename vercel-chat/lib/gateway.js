const limits = new Map();
const headers = {'Cache-Control':'no-store','X-Content-Type-Options':'nosniff','Referrer-Policy':'no-referrer','Content-Security-Policy':"default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"};
function reply(body,status=200,type='application/json'){return new Response(type==='application/json'?JSON.stringify(body):body,{status,headers:{...headers,'Content-Type':type}})}
function gateway(env){
  try { const u = new URL(env.GUEST_GATEWAY_URL); if(u.protocol==='https:' && !u.username && !u.password && !u.search && !u.hash && u.pathname==='/')return u.origin; } catch {}
  return null;
}
export default {async fetch(request,env){
  const url=new URL(request.url), path=url.pathname;
  const base=gateway(env);
  if(path==='/api/status'&&request.method==='GET'){
    if(base)try {
      const res=await fetch(base+'/api/status',{redirect:'error',signal:AbortSignal.timeout(8000)});
      if(res.ok){const d=await res.json();return reply({available:d.available===true,model:d.model||null,peers:d.peers||0,covered:d.covered||0,stages:d.stages||0});}
    }catch{}
    return reply({available:false,model:null,peers:0,stages:0});
  }
  if(path!=='/api/chat'||request.method!=='POST')return reply({error:'Not found'},404);
  if(!base)return reply({error:'The Common-dev inference gateway is not connected.'},503);
  if(request.headers.get('Origin')!==url.origin)return reply({error:'Cross-origin requests are not allowed.'},403);
  if(!request.headers.get('Content-Type')?.startsWith('application/json'))return reply({error:'Use JSON.'},415);
  const len=Number(request.headers.get('Content-Length'));
  if(len>49152)return reply({error:'Conversation is too large.'},413);
  let messages;
  try{
    const reader=request.body.getReader();let size=0,chunks=[];
    try{while(true){const {done,value}=await reader.read();if(done)break;size+=value.byteLength;if(size>49152){await reader.cancel();return reply({error:'Conversation is too large.'},413)}chunks.push(value)}}finally{reader.releaseLock()}
    const bytes=new Uint8Array(size);let offset=0;for(const c of chunks){bytes.set(c,offset);offset+=c.byteLength}
    messages=JSON.parse(new TextDecoder().decode(bytes)).messages;
    if(!Array.isArray(messages)||messages.length<1||messages.length>19||messages.length%2!==1||messages.some((m,i)=>m.role!==(i%2===0?'user':'assistant')||typeof m.content!=='string'||!m.content.trim())||messages.reduce((n,m)=>n+m.content.length,0)>12000)throw Error();
    messages=messages.map(({role,content})=>({role,content}));
  }catch{return reply({error:'Invalid conversation.'},400)}
  const ip=request.headers.get('x-vercel-forwarded-for')||'unknown', now=Date.now();
  for(const [k,v] of limits)if(now-v.start>60000)limits.delete(k);
  if(limits.size>=4096&&!limits.has(ip))return reply({error:'Too many requests.'},429);
  const rate=limits.get(ip)||{start:now,count:0};if(rate.count>=6)return reply({error:'Try again in a minute.'},429);rate.count++;limits.set(ip,rate);
  try{
    const res=await fetch(base+'/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({messages}),redirect:'error',signal:AbortSignal.any([request.signal,AbortSignal.timeout(240000)])});
    if(!res.ok)return reply({error:res.status===429?'The network is busy. Try again shortly.':'The Common-dev model is not available.'},res.status===429?429:503);
    if(!res.headers.get('Content-Type')?.startsWith('text/event-stream'))return reply({error:'Invalid network response.'},502);
    return new Response(res.body,{headers:{...headers,'Content-Type':'text/event-stream'}});
  }catch{return reply({error:'The Common-dev network is unavailable.'},503)}
}};
