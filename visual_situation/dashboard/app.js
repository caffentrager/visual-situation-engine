"use strict";

const $ = id => document.getElementById(id);
let config, token = "", needsAuth = false, ready = false, status = {}, session = 0;
let sockets = [], eventId = 0, previewURL = null, fetchingPreview = false;
const samples = [];

function notice(message) {
  $("notice").textContent = message;
  $("notice").hidden = !message;
}

async function request(path, method = "GET", data) {
  const headers = token ? {Authorization: "Bearer " + token} : {};
  if (data !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch(path, {method, headers, body: JSON.stringify(data), cache: "no-store"});
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === "string" ? error.detail :
      error.detail ? JSON.stringify(error.detail) : "HTTP " + response.status);
  }
  return response;
}

async function json(...args) { return (await request(...args)).json(); }

function element(tag, content) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  return node;
}

function sourceFields() {
  for (const [field, kind] of [["monitor","desktop"],["camera","webcam"],["video","video"]]) {
    $(field + "-field").hidden = $("source").value !== kind;
  }
}

function detectorFields() {
  const enabled = $("detector").value === "ssdlite-person";
  $("detector-confidence-field").hidden = !enabled;
  $("detector-confidence").disabled = !enabled;
}

function setConfig(next) {
  config = next;
  const m = config.model, c = config.capture, picker = $("label-list"), selected = picker.value;
  for (const [id, value] of Object.entries({model:m.id, device:m.device, precision:m.precision, size:m.image_size,
      source:c.kind, monitor:c.monitor, camera:c.camera, "input-fps":c.fps, video:c.video_path || ""})) $(id).value = value;
  $("preview-enabled").checked = config.privacy.preview;
  $("detector").value = config.detector.kind;
  $("detector-confidence").value = config.detector.min_confidence ?? .4;
  $("config-json").value = JSON.stringify(config, null, 2);
  picker.replaceChildren(new Option("새 상황", ""), ...config.labels.map(item => new Option(item.label, item.label)));
  picker.value = config.labels.some(item => item.label === selected) ? selected : "";
  sourceFields();
  detectorFields();
}

function showPreview(url) {
  if (previewURL) URL.revokeObjectURL(previewURL);
  previewURL = url;
  if (url) $("preview").src = url;
  else $("preview").removeAttribute("src");
  $("preview").hidden = !url;
  $("no-preview").hidden = Boolean(url);
}

function setStatus(next) {
  status = next;
  $("status").textContent = next.capturing ? "캡처 중" : next.worker_active ? "중지 중" : "캡처 중지";
  $("status").classList.toggle("live", next.capturing);
  $("runtime").textContent = [next.model, next.device, next.precision].filter(Boolean).join(" · ");
  $("source-info").textContent = [next.source, next.capture_backend].filter(Boolean).join(" · ") || "대기 중";
  $("start").disabled = !ready || next.worker_active;
  $("stop").disabled = !ready || !next.worker_active;
  for (const form of ["settings","label","advanced"]) $(form).querySelector("button").disabled = !ready || next.worker_active;
  if (next.error || next.fallback_reason) notice(next.error || next.fallback_reason);
  if (!next.capturing) showPreview(null);
}

function draw() {
  const canvas = $("graph"), w = canvas.clientWidth, h = canvas.clientHeight, dpi = window.devicePixelRatio || 1;
  canvas.width = w * dpi; canvas.height = h * dpi;
  const g = canvas.getContext("2d"); g.scale(dpi,dpi);
  const left = 34, bottom = h - 15, max = Math.max(.2, ...samples.map(s => Math.max(s.pixel_change,s.image_distance || 0)));
  const x = i => left + (w - left - 16) * (i + 90 - samples.length) / 89;
  const y = value => bottom - (bottom - 12) * value / max;
  g.font = "10px system-ui";
  for (const value of [0,max/2,max]) {
    g.strokeStyle = "#353d41"; g.fillStyle = "#a9b0b4";
    g.beginPath(); g.moveTo(left,y(value)); g.lineTo(w - 16,y(value)); g.stroke();
    g.fillText(value.toFixed(2),5,y(value) + 3);
  }
  for (const [key,color] of [["pixel_change","#ffc371"],["image_distance","#75d8bb"]]) {
    g.strokeStyle = color; g.beginPath();
    let first = true;
    samples.forEach((s,i) => {
      if (s[key] == null) return;
      if (first) g.moveTo(x(i),y(s[key]));
      else g.lineTo(x(i),y(s[key]));
      first = false;
    });
    g.stroke();
  }
  g.fillStyle = "#ff9391";
  samples.forEach((s,i) => { if (s.scene_changed) g.fillRect(x(i) - 1,12,2,bottom-12); });
}

function renderContext(ctx) {
  $("scene").textContent = ctx?.scene ? ctx.scene.label + " · " + ctx.scene.duration_seconds.toFixed(1) + " s" : "—";
  $("context").textContent = ctx?.vlm_context || ctx?.context || "프레임 분석 대기 중";
  const rows = (ctx?.scores || []).toSorted((a,b) => b.smoothed_similarity - a.smoothed_similarity).map(score => {
    const row = element("li"), line = element("div"), name = element("span",score.label), meter = element("meter");
    line.className = "line"; name.classList.toggle("active",score.active);
    const value = element("span",score.smoothed_similarity.toFixed(3));
    value.title = "현재 유사도 " + score.similarity.toFixed(3);
    meter.min = -1; meter.max = 1; meter.value = score.smoothed_similarity;
    meter.setAttribute("aria-label",score.label);
    line.append(name,value); row.append(line,meter); return row;
  });
  $("scores").replaceChildren(...(rows.length ? rows : [element("li","분석 결과 대기 중")]));
  if (ctx && ctx.timestamp !== samples.at(-1)?.timestamp) {
    samples.push(ctx);
    if (samples.length > 90) samples.shift();
    draw();
  }
}

function renderEvent(entry) {
  if (entry.id <= eventId) return;
  const list = $("events");
  if (!eventId) list.replaceChildren();
  eventId = entry.id;
  const item = element("li"), time = element("time",new Date(entry.timestamp).toLocaleTimeString());
  time.dateTime = entry.timestamp;
  item.append(time,element("span",[entry.type,entry.label,entry.name].filter(Boolean).join(" · ")));
  list.prepend(item);
  if (list.children.length > 60) list.lastElementChild.remove();
  $("event-count").textContent = list.children.length + "개";
}

function renderMetrics(metrics) {
  const f = x => x == null ? "—" : x.toFixed(1);
  $("fps").textContent = f(metrics.capture_fps) + " / " + f(metrics.inference_fps);
  $("latency").textContent = f(metrics.inference_ms) + " / " + f(metrics.inference_p95_ms) + " ms";
  $("vram").textContent = metrics.gpu_vram_total_bytes == null ? "—" :
    f(metrics.gpu_vram_used_bytes / 2**30) + " / " + f(metrics.gpu_vram_total_bytes / 2**30) + " GiB";
  $("gpu").textContent = metrics.gpu_utilization_percent == null ? "—" : metrics.gpu_utilization_percent + "%";
}

function subscribe(channel, render, current) {
  if (current !== session) return;
  const base = (location.protocol === "https:" ? "wss://" : "ws://") + location.host;
  const ws = new WebSocket(base + "/ws/" + channel + (channel === "events" ? "?after=" + eventId : ""));
  sockets.push(ws);
  ws.onopen = () => { if (needsAuth) ws.send(JSON.stringify({token})); };
  ws.onmessage = e => { if (current === session) render(JSON.parse(e.data)); };
  ws.onclose = () => {
    sockets = sockets.filter(socket => socket !== ws);
    if (current === session && ready) setTimeout(() => subscribe(channel,render,current),1200);
  };
}

async function connect() {
  session++; ready = false;
  sockets.forEach(socket => socket.close());
  const [models,next,status] = await Promise.all([json("/models"),json("/config"),json("/status")]);
  $("model").replaceChildren(...models.map(m => new Option(m.id.replace("google/",""),m.id)));
  setConfig(next); ready = true; notice(""); setStatus(status); $("auth").hidden = true;
  for (const [channel,render] of [["context",renderContext],["events",renderEvent],["metrics",renderMetrics]]) subscribe(channel,render,session);
}

function form(id, submit) {
  $(id).addEventListener("submit", async event => {
    event.preventDefault();
    try { await submit(); } catch (error) { notice(error.message); }
  });
}

form("auth",async () => { token = $("token").value; await connect(); $("token").value = ""; });
form("settings",async () => {
  const next = structuredClone(config);
  Object.assign(next.model,{id:$("model").value, device:$("device").value, precision:$("precision").value, image_size:$("size").valueAsNumber});
  Object.assign(next.capture,{kind:$("source").value, monitor:$("monitor").valueAsNumber,
    camera:$("camera").valueAsNumber, fps:$("input-fps").valueAsNumber, video_path:$("video").value || null});
  next.capture.idle_fps = Math.min(next.capture.idle_fps,next.capture.fps);
  next.privacy.preview = $("preview-enabled").checked;
  next.detector.kind = $("detector").value;
  if (next.detector.kind === "ssdlite-person") next.detector.min_confidence = $("detector-confidence").valueAsNumber;
  setConfig(await json("/config","PUT",next)); notice("설정을 저장했습니다.");
});
form("advanced",async () => {
  setConfig(await json("/config","PUT",JSON.parse($("config-json").value))); notice("설정을 저장했습니다.");
});
form("label",async () => {
  const label = $("label-name").value.trim(), old = config.labels.find(l => l.label === label);
  const prompts = $("prompts").value.split(/\r?\n/).map(p => p.trim()).filter(Boolean);
  setConfig(await json("/labels","POST",{label,prompts,enter:$("enter").valueAsNumber,
    exit:$("exit").valueAsNumber,context:old?.context || null}));
  $("label-list").value = label; notice("라벨을 저장했습니다.");
});
$("label-list").addEventListener("change",() => {
  const item = config.labels.find(l => l.label === $("label-list").value);
  $("label-name").value = item?.label || ""; $("prompts").value = item?.prompts.join("\n") || "";
  $("enter").value = item?.enter ?? .21; $("exit").value = item?.exit ?? .18;
});
$("source").addEventListener("change",sourceFields);
$("detector").addEventListener("change",detectorFields);
for (const id of ["start","stop"]) $(id).addEventListener("click",async () => {
  $(id).disabled = true; notice("");
  try {
    if (id === "start") { samples.length = 0; draw(); }
    setStatus(await json("/capture/" + id,"POST"));
  } catch (error) { notice(error.message); setStatus(status); }
});
setInterval(async () => {
  if (ready) try { setStatus(await json("/status")); } catch (error) { notice(error.message); }
},1000);
setInterval(async () => {
  if (!ready || !status.capturing || !config.privacy.preview || fetchingPreview) return;
  fetchingPreview = true;
  try {
    const blob = await (await request("/preview.jpg")).blob();
    if (status.capturing) showPreview(URL.createObjectURL(blob));
  } catch { showPreview(null); }
  finally { fetchingPreview = false; }
},200);
new ResizeObserver(draw).observe($("graph"));
json("/health").then(health => {
  needsAuth = health.auth_required;
  if (needsAuth) $("auth").hidden = false;
  else return connect();
}).catch(error => notice(error.message));
