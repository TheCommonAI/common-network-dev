"use strict";
const el = id => document.getElementById(id);
let history = [], active = null, available = false;
const params = new URLSearchParams(location.hash.slice(1));
const host = params.get("host"), key = params.get("key");
const guest = typeof host === "string" && (/^[a-z0-9-]+\.trycloudflare\.com$/.test(host) || /^[a-z0-9-]+(?:\.[a-z0-9-]+)*\.ts\.net$/.test(host)) &&
  typeof key === "string" && /^[A-Za-z0-9_-]{43}$/.test(key);
const malformed = !!location.hash && !guest;
function networkFetch(path, options = {}) {
  const headers = new Headers(options.headers);
  if (guest) headers.set("Authorization", "Bearer " + key);
  return fetch((guest ? "https://" + host : "") + path, {...options, headers,
    redirect:"error", referrerPolicy:"no-referrer", credentials:"omit"});
}
const promptBox = el("prompt"), send = el("send"), stop = el("stop"), feedback = el("feedback");
function controls() {
  send.disabled = !!active || !available;
  stop.hidden = !active;
  send.hidden = !!active;
}
async function status() {
  try {
    if (malformed) throw new Error("Invalid guest link");
    const response = await networkFetch("/api/status", {cache:"no-store"});
    if (response.status === 401) { available=false; el("dot").classList.remove("online"); el("network").textContent="Guest key expired"; controls(); return; }
    const data = await response.json();
    available = data.available === true;
    el("dot").classList.toggle("online", available);
    el("network").textContent = available ? ((data.model || "Common") + " · online") : data.stages ? "Waiting for layer coverage" : guest ? "Host offline" : "Guest link required";
  } catch {
    available = false; el("dot").classList.remove("online"); el("network").textContent = malformed ? "Invalid guest link" : guest ? "Host offline" : "Guest link required";
  }
  controls();
}
function message(role, content) {
  const node = document.createElement("article");
  node.className = "message " + role;
  const label = document.createElement("strong");
  label.textContent = role === "user" ? "You" : "Common";
  const text = document.createElement("div");
  text.textContent = content;
  node.append(label, text);
  el("messages").append(node);
  return text;
}
function reset() {
  if (active) active.abort();
  active = null; history = [];
  el("messages").replaceChildren();
  el("intro").hidden = false;
  feedback.textContent = "";
  controls();
  promptBox.focus();
}
el("new").addEventListener("click", reset);
stop.addEventListener("click", () => active?.abort());
document.querySelectorAll(".suggestions button").forEach(b=>b.addEventListener("click",()=>{promptBox.value=b.textContent;promptBox.focus()}));
promptBox.addEventListener("keydown", e => {
  if(e.key==="Enter" && !e.shiftKey && !e.isComposing && !send.disabled){e.preventDefault();el("composer").requestSubmit();}
});
el("composer").addEventListener("submit", async e => {
  e.preventDefault();
  const question=promptBox.value.trim();
  if (!question || active || !available) return;
  const controller=new AbortController(); active=controller;controls();
  const requestHistory=[...history,{role:"user",content:question}];
  while(requestHistory.length>19 || requestHistory.reduce((n,m)=>n+m.content.length,0)>12000) requestHistory.splice(0,2);
  el("intro").hidden=true; message("user",question); promptBox.value="";
  const answer=message("assistant",""); feedback.textContent="Connecting to the network…";
  let completed=false;
  try {
    const result=await networkFetch("/api/chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({messages:requestHistory}),signal:controller.signal});
    if(!result.ok){let error=await result.json().catch(()=>({}));throw new Error(error.error||"Network request failed.");}
    const reader=result.body.getReader(), decoder=new TextDecoder(); let buffer="";
    try {
      while(true){
        const {done,value}=await reader.read();buffer+=decoder.decode(value,{stream:!done});
        const events=buffer.split(/\r?\n\r?\n/);buffer=events.pop();
        for(const event of events){
          const line=event.split(/\r?\n/).find(l=>l.startsWith("data:"));
          if(!line)continue;
          const data=line.slice(5).trim();
          if(data==="[DONE]"){completed=true;break;}
          const chunk=JSON.parse(data);
          if(chunk.error)throw new Error(chunk.error.message||"Model generation failed.");
          const text=chunk.choices?.[0]?.delta?.content;
          if(typeof text==="string"){answer.textContent+=text;feedback.textContent="";}
          if(chunk.choices?.[0]?.finish_reason==="error")throw new Error("The model could not finish.");
        }
        if(completed||done)break;
      }
    } finally {await reader.cancel().catch(()=>{});}
    if(!completed)throw new Error("The connection ended before the response finished.");
    if(active===controller){history=[...requestHistory,{role:"assistant",content:answer.textContent||"(No response)"}];feedback.textContent="";}
  } catch(error) {
    if(active===controller){
      feedback.textContent=error.name==="AbortError"?"Response stopped.":error.message;
      if(!answer.textContent)answer.textContent="No response received.";
      promptBox.value=question;
    }
  } finally {if(active===controller){active=null;controls();promptBox.focus();}}
});
status();setInterval(status,15000);
