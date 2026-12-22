(()=>{"use strict";
const $=id=>document.getElementById(id),KEY="nano-1q6op-v3",LABELS=["Приветствие","Вопрос","Команда / действие"];
const rand=()=>(Math.random()*2-1)*.2;
const fresh=()=>({w1:Array.from({length:6},()=>Array.from({length:6},rand)),b1:Array.from({length:6},rand),w2:Array.from({length:3},()=>Array.from({length:6},rand)),b2:Array.from({length:3},rand),skip:Array.from({length:4},rand)});
let state={model:fresh(),samples:[],steps:0,loss:null,knowledge:[],settings:{web:false,auto:false}};
try{const x=JSON.parse(localStorage.getItem(KEY)||"null");if(x?.model&&Array.isArray(x.knowledge))state={...state,...x,settings:{web:false,auto:false,...x.settings}}}catch{}
const save=()=>{try{localStorage.setItem(KEY,JSON.stringify(state))}catch(e){console.warn("Не удалось сохранить данные",e)}};
const esc=s=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const norm=s=>String(s).toLocaleLowerCase("ru").replace(/[^\p{L}\p{N}]+/gu," ").trim();
const words=s=>norm(s).split(/\s+/).filter(w=>w.length>2&&!/^(что|это|как|для|или|при|про|так|вот|где|когда|почему|зачем|мне|тебе|есть|был|будет|такое|такой)$/i.test(w));
function addMessage(role,html){$("welcome").hidden=true;$("chat").classList.add("has-messages");const a=document.createElement("article");a.className="message "+role;a.innerHTML='<div class="message-avatar">'+(role==="assistant"?"n":"↗")+'</div><div class="message-content"><div class="message-author">'+(role==="assistant"?"nano":"ты")+' <span>сейчас</span></div><div class="bubble">'+html+"</div></div>";$("chat").append(a);$("chat").scrollTop=$("chat").scrollHeight;return a}
function features(t){const s=t.toLowerCase(),a=[...s],w=s.split(/\s+/).filter(Boolean);return[Math.min(a.length/120,1),/[?？]/.test(s)?1:0,/[.!?]$/.test(s)?1:0,/\b(привет|здравствуй|салам|хай|hello|hi)\b/i.test(s)?1:0,a.length?a.filter(c=>/\d/.test(c)).length/a.length:0,Math.min(w.length/20,1)]}
function forward(x){const m=state.model,h=m.w1.map((r,j)=>1/(1+Math.exp(-r.reduce((s,v,i)=>s+v*x[i],m.b1[j])))),z=m.w2.map((r,k)=>r.reduce((s,v,j)=>s+v*h[j],m.b2[k]));z[0]+=m.skip[0]*x[0]+m.skip[1]*x[1];z[1]+=m.skip[2]*x[2];z[2]+=m.skip[3]*x[3];const max=Math.max(...z),e=z.map(v=>Math.exp(v-max)),sum=e.reduce((a,b)=>a+b,0);return{h,p:e.map(v=>v/sum)}}
function trainOne(s,lr){const m=state.model,x=features(s.text),o=forward(x),d=o.p.map((p,k)=>p-(k===s.label?1:0)),old=m.w2.map(r=>r.slice());for(let k=0;k<3;k++){for(let j=0;j<6;j++)m.w2[k][j]-=lr*d[k]*o.h[j];m.b2[k]-=lr*d[k]}m.skip[0]-=lr*d[0]*x[0];m.skip[1]-=lr*d[0]*x[1];m.skip[2]-=lr*d[1]*x[2];m.skip[3]-=lr*d[2]*x[3];for(let j=0;j<6;j++){let g=0;for(let k=0;k<3;k++)g+=d[k]*old[k][j];const v=g*o.h[j]*(1-o.h[j]);for(let i=0;i<6;i++)m.w1[j][i]-=lr*v*x[i];m.b1[j]-=lr*v}return-Math.log(Math.max(o.p[s.label],1e-12))}
async function searchWeb(q){const u="https://ru.wikipedia.org/w/api.php?action=query&list=search&srsearch="+encodeURIComponent(q)+"&srlimit=1&format=json&origin=*";const r=await fetch(u);if(!r.ok)throw Error("HTTP "+r.status);const hit=(await r.json()).query?.search?.[0];if(!hit)return null;const p=await fetch("https://ru.wikipedia.org/api/rest_v1/page/summary/"+encodeURIComponent(hit.title));if(!p.ok)throw Error("Не удалось загрузить статью");const d=await p.json();return{title:hit.title,text:d.extract||"Краткое описание отсутствует.",url:d.content_urls?.desktop?.page||"https://ru.wikipedia.org/wiki/"+encodeURIComponent(hit.title)}}
let localGenerator=null,modelLoading=null;

// Загружает опубликованные ONNX-части, проверяет SHA-256, собирает исходный файл
// и сохраняет его в Cache Storage. Transformers.js получает его через fetch-перехватчик.
const MODEL_RELEASE="https://github.com/Vixxx1Vo/nano-1q6op/releases/download/qwen2.5-0.5b-q4f16-parts-v1/";
const MODEL_CACHE="nano-qwen2.5-q4f16-v1";
const MODEL_CACHE_KEY=new URL("./__nano_model__/model_q4f16.onnx",location.href).href;
const nativeFetch=window.fetch.bind(window);
let assembledModelPromise=null;
const formatMiB=n=>(n/1048576).toFixed(1)+" MiB";
async function getBundledModel(){
  const cache=await caches.open(MODEL_CACHE);
  const key=new Request(MODEL_CACHE_KEY);
  const cached=await cache.match(key);
  if(cached){$("modelStatus").textContent="Наша модель уже сохранена на устройстве. Подключаю…";return cached}
  if(assembledModelPromise)return assembledModelPromise;
  assembledModelPromise=(async()=>{
    $("modelStatus").textContent="Получаю манифест нашей модели…";
    const mr=await nativeFetch(MODEL_RELEASE+"parts-manifest.json",{cache:"no-store"});
    if(!mr.ok)throw Error("Не удалось получить манифест модели: HTTP "+mr.status);
    const manifest=await mr.json();
    if(manifest.format!=="nano-transport-parts-v1"||!Array.isArray(manifest.parts)||!manifest.parts.length)throw Error("Некорректный манифест модели");
    const chunks=[];let total=0;
    for(let i=0;i<manifest.parts.length;i++){
      const part=manifest.parts[i];
      $("modelStatus").textContent="Загружаю нашу модель: часть "+(i+1)+"/"+manifest.parts.length+" · "+formatMiB(total)+" / "+formatMiB(manifest.size);
      const response=await nativeFetch(MODEL_RELEASE+encodeURIComponent(part.file),{cache:"no-store"});
      if(!response.ok)throw Error("Ошибка загрузки "+part.file+": HTTP "+response.status);
      const bytes=await response.arrayBuffer();
      if(bytes.byteLength!==part.size)throw Error("Размер "+part.file+" не совпадает с манифестом");
      const digest=[...new Uint8Array(await crypto.subtle.digest("SHA-256",bytes))].map(x=>x.toString(16).padStart(2,"0")).join("");
      if(digest!==part.sha256)throw Error("SHA-256 не совпадает для "+part.file);
      chunks.push(bytes);total+=bytes.byteLength;
      $("modelStatus").textContent="Проверено "+(i+1)+"/"+manifest.parts.length+" частей · "+formatMiB(total);
    }
    if(total!==manifest.size)throw Error("Итоговый размер модели не совпадает с манифестом");
    const blob=new Blob(chunks,{type:"application/octet-stream"});
    const wholeHash=[...new Uint8Array(await crypto.subtle.digest("SHA-256",await blob.arrayBuffer()))].map(x=>x.toString(16).padStart(2,"0")).join("");
    if(wholeHash!==manifest.sha256)throw Error("SHA-256 собранной модели не совпадает");
    const saved=new Response(blob,{headers:{"Content-Type":"application/octet-stream","Content-Length":String(blob.size)}});
    await cache.put(key,saved.clone());
    $("modelStatus").textContent="Модель собрана и сохранена на устройстве ("+formatMiB(blob.size)+"). Запускаю ONNX…";
    return saved;
  })().catch(e=>{assembledModelPromise=null;throw e});
  return assembledModelPromise;
}
window.fetch=async function(input,init){
  let url="";
  try{url=typeof input==="string"?input:input.url}catch{}
  if(/\/onnx\/model_q4f16\.onnx(?:[?#].*)?$/.test(url))return getBundledModel();
  return nativeFetch(input,init);
};
async function loadLocalModel(){if(localGenerator)return localGenerator;if(modelLoading)return modelLoading;$("modelStatus").textContent="Подключаю движок и нашу модель из GitHub Release…";$("connection").textContent="Подготовка локальной модели…";modelLoading=(async()=>{try{const lib=await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.2");lib.env.allowLocalModels=false;lib.env.useBrowserCache=true;lib.env.backends.onnx.wasm.numThreads=1;const progress=p=>{const file=(p.file||"файл модели").split("/").pop();if(p.status==="initiate")$("modelStatus").textContent="Подготовка загрузки: "+file+"…";else if(p.status==="progress")$("modelStatus").textContent="Скачивание "+file+": "+Math.round(p.progress||0)+"%";else if(p.status==="done")$("modelStatus").textContent=file+" скачан. Создаю сессию модели…";else $("modelStatus").textContent="Инициализация модели…"};if(navigator.gpu){$("modelStatus").textContent="Обнаружен WebGPU. Пробую облегчённую сборку Q4F16 (около 483 МБ)…";try{localGenerator=await lib.pipeline("text-generation","onnx-community/Qwen2.5-0.5B-Instruct",{device:"webgpu",dtype:"q4f16",progress_callback:progress})}catch(gpuError){console.warn("WebGPU Q4F16 недоступен, переключаюсь на WASM Q8:",gpuError);$("modelStatus").textContent="WebGPU не запустился. Переключаюсь на совместимый WASM Q8…";localGenerator=await lib.pipeline("text-generation","onnx-community/Qwen2.5-0.5B-Instruct",{device:"wasm",dtype:"q8",progress_callback:progress})}}else{$("modelStatus").textContent="WebGPU недоступен. Использую WASM Q8 (около 512 МБ)…";localGenerator=await lib.pipeline("text-generation","onnx-community/Qwen2.5-0.5B-Instruct",{device:"wasm",dtype:"q8",progress_callback:progress})}$("modelStatus").textContent="Модель готова. Можно общаться.";$("connection").textContent="Qwen2.5 · готова";return localGenerator}catch(e){localGenerator=null;modelLoading=null;$("modelStatus").textContent="Загрузка не удалась: "+e.message+" Можно попробовать ещё раз.";$("connection").textContent="Модель не загружена";throw e}})();return modelLoading}
function relatedKnowledge(q){const qw=words(q);return state.knowledge.map(k=>{const kw=words(k.q+" "+k.tags),overlap=qw.filter(w=>kw.includes(w)).length;return{k,score:overlap+overlap/Math.max(1,Math.min(qw.length,kw.length))}}).filter(x=>x.score>=1.7).sort((a,b)=>b.score-a.score).slice(0,4).map(x=>x.k)}
async function answer(q){const related=relatedKnowledge(q);try{const gen=await loadLocalModel(),context=related.length?"\nСохранённые пользователем знания:\n"+related.map(k=>"Тема: "+k.q+"\nФакт: "+k.answer).join("\n"):"";const prompt="<|im_start|>system\nТы nano — локальный русскоязычный ИИ-помощник. Отвечай естественно, прямо и полезно. Не выдумывай факты; если не знаешь, честно скажи. Используй сохранённые знания, если они относятся к вопросу."+context+"<|im_end|>\n<|im_start|>user\n"+q+"<|im_end|>\n<|im_start|>assistant\n";const out=await gen(prompt,{max_new_tokens:220,temperature:.7,do_sample:true,return_full_text:false});let t=out?.[0]?.generated_text;if(Array.isArray(t))t=t.at(-1)?.content||"";t=String(t||"").replace(/<\|im_end\|>[\s\S]*$/,"").trim();if(!t)throw Error("Модель вернула пустой ответ");return"<p>"+esc(t).replace(/\n/g,"<br>")+"</p><small>Сгенерировано локально · Qwen2.5 0.5B"+(related.length?" · использована память":"")+"</small>"}catch(e){return"<p>Не удалось получить ответ от локальной модели.</p><small>"+esc(e.message)+" Открой настройки и попробуй загрузить модель ещё раз. Если iPhone выгрузил вкладку, обнови страницу и повтори запуск.</small>"}}
$("chatForm").addEventListener("submit",async e=>{e.preventDefault();const q=$("messageInput").value.trim();if(!q)return;$("messageInput").value="";$("messageInput").style.height="";addMessage("user","<p>"+esc(q)+"</p>");const wait=addMessage("assistant","<p>Думаю…</p>");$("sendBtn").disabled=true;const result=await answer(q);wait.querySelector(".bubble").innerHTML=result;$("sendBtn").disabled=false;$("messageInput").focus()});
$("messageInput").addEventListener("input",e=>{e.target.style.height="auto";e.target.style.height=Math.min(e.target.scrollHeight,150)+"px"});
document.querySelectorAll("[data-prompt]").forEach(b=>b.addEventListener("click",()=>{$("messageInput").value=b.dataset.prompt;$("messageInput").focus()}));
$("settingsOpen").onclick=$("settingsShortcut").onclick=()=> $("settings").showModal();
$("settingsClose").onclick=()=>$("settings").close();
$("teachBtn").onclick=()=>{const q=$("teachQuestion").value.trim(),a=$("teachAnswer").value.trim();if(!q||!a)return alert("Заполни тему и информацию.");state.knowledge.unshift({q,answer:a,tags:norm(q),source:"user"});$("teachQuestion").value="";$("teachAnswer").value="";save();renderKnowledge()};
function renderKnowledge(){$("knowledgeList").innerHTML=state.knowledge.map((k,i)=>'<div class="knowledge"><div><b>'+esc(k.q)+'</b><p>'+esc(k.answer)+'</p><small>Сохранено локально</small></div><button data-k="'+i+'" class="remove" aria-label="Удалить знание">×</button></div>').join("")||'<p class="inline-status">Память пока пуста.</p>';$("memoryCount").textContent=state.knowledge.length+" знаний в памяти"}
$("knowledgeList").onclick=e=>{const b=e.target.closest("[data-k]");if(!b)return;state.knowledge.splice(+b.dataset.k,1);save();renderKnowledge()};
$("addSampleBtn").onclick=()=>{const text=$("sampleText").value.trim();if(!text)return;state.samples.push({text,label:+$("sampleClass").value});$("sampleText").value="";renderSamples();save()};
function renderSamples(){$("samples").innerHTML=state.samples.map((s,i)=>'<div class="knowledge"><div>'+esc(s.text)+'<p>'+LABELS[s.label]+'</p></div><button class="remove" data-s="'+i+'" aria-label="Удалить пример">×</button></div>').join("")||'<p class="inline-status">Примеров пока нет.</p>'}
$("samples").onclick=e=>{const b=e.target.closest("[data-s]");if(!b)return;state.samples.splice(+b.dataset.s,1);save();renderSamples()};
$("trainBtn").onclick=()=>{if(!state.samples.length){$("trainStatus").textContent="Добавь хотя бы один пример.";return}const epochs=Math.max(1,Math.min(2000,+$("epochs").value||100)),lr=Math.max(.0001,Math.min(1,+$("learningRate").value||.08));let loss=0;for(let ep=0;ep<epochs;ep++)for(const s of state.samples){loss=trainOne(s,lr);state.steps++}state.loss=loss;renderStats();renderWeights();$("trainStatus").textContent="Обучение завершено. Параметры классификатора обновлены.";save()};
function renderStats(){$("steps").textContent=state.steps;$("loss").textContent=state.loss==null?"—":state.loss.toFixed(4);const acc=state.samples.length?state.samples.filter(s=>{const p=forward(features(s.text)).p;return p.indexOf(Math.max(...p))===s.label}).length/state.samples.length:0;$("accuracy").textContent=state.samples.length?Math.round(acc*100)+"%":"—"}
function renderWeights(){const m=state.model,a=[];m.w1.forEach((r,j)=>r.forEach((v,i)=>a.push(["W1 "+j+","+i,v])));m.b1.forEach((v,i)=>a.push(["B1 "+i,v]));m.w2.forEach((r,j)=>r.forEach((v,i)=>a.push(["W2 "+j+","+i,v])));m.b2.forEach((v,i)=>a.push(["B2 "+i,v]));m.skip.forEach((v,i)=>a.push(["SKIP "+i,v]));$("weights").innerHTML=a.map(([n,v])=>"<span>"+n+": "+v.toFixed(5)+"</span>").join("")}
$("loadModelBtn").onclick=()=>loadLocalModel().catch(()=>{});
$("exportBtn").onclick=()=>{const blob=new Blob([JSON.stringify(state,null,2)],{type:"application/json"}),u=URL.createObjectURL(blob),a=document.createElement("a");a.href=u;a.download="nano-1q6op-backup.json";a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};
$("importFile").onchange=async e=>{const f=e.target.files[0];if(!f)return;try{const x=JSON.parse(await f.text());if(!x.model||!Array.isArray(x.knowledge))throw Error("Неверный формат");state={...state,...x,settings:{web:false,auto:false,...x.settings}};save();renderAll();alert("Резервная копия импортирована.")}catch(err){alert("Ошибка импорта: "+err.message)}e.target.value=""};
$("resetBtn").onclick=()=>{if(!confirm("Удалить память, примеры и обученные веса?"))return;state={model:fresh(),samples:[],steps:0,loss:null,knowledge:[],settings:{web:false,auto:false}};save();renderAll();$("settings").close()};
function renderAll(){renderKnowledge();renderSamples();renderStats();renderWeights()}
$("connection").textContent=navigator.onLine?"Локальная модель не загружена":"Офлайн · модель не загружена";window.addEventListener("online",()=>{if(!localGenerator)$("connection").textContent="Интернет доступен · модель не загружена"});window.addEventListener("offline",()=> $("connection").textContent=localGenerator?"Qwen2.5 · готова":"Офлайн · модель не загружена");renderAll();
})();