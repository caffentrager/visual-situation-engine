/* Local browser smoke test with a synthetic input video. Run with Node.js 22+. */
import assert from "node:assert/strict";
import {spawn, spawnSync} from "node:child_process";
import {mkdtemp, readFile, writeFile} from "node:fs/promises";
import {createServer} from "node:net";
import {resolve, join} from "node:path";
import {setTimeout as delay} from "node:timers/promises";

const [chromium, python] = process.argv.slice(2);
if (!chromium || !python) throw new Error("Usage: node tests/dashboard.mjs <Chromium executable> <Python executable>");
const work = await mkdtemp(resolve(".runtime/tmp/dashboard-"));
const config = join(work, "test-config.json");
const movie = join(work, "shapes.avi");
const env = {...process.env, HF_HOME: resolve(".runtime/huggingface"), HF_HUB_OFFLINE: "1",
  HF_HUB_DISABLE_PROGRESS_BARS: "1", VISION_API_TOKEN: ""};
const py = resolve(python);
const fixture = spawnSync(py, ["-c", [
  "import cv2, numpy as np, sys",
  "out = cv2.VideoWriter(sys.argv[1], cv2.VideoWriter_fourcc(*'MJPG'), 10, (320, 180))",
  "assert out.isOpened()",
  "for i in range(120):",
  "    rgb = np.zeros((180,320,3), np.uint8)",
  "    if i < 60: cv2.rectangle(rgb,(70,20),(250,160),(20,10,230),-1)",
  "    else: cv2.circle(rgb,(160,90),70,(22,225,10),-1)",
  "    out.write(rgb)",
  "out.release()"
].join("\n"), movie], {env, encoding: "utf8"});
assert.equal(fixture.status, 0, fixture.stderr);

await writeFile(config, JSON.stringify({
  model: {offline: true},
  capture: {kind: "video", video_path: movie, fps: 5},
  labels: [{label:"red", prompts:["a big red rectangle on a black background"],enter:.14,exit:.11},
           {label:"green", prompts:["a green circle on a black background"],enter:.14,exit:.11}]
}));

const portProbe = createServer();
await new Promise(resolve => portProbe.listen(0, "127.0.0.1", resolve));
const port = portProbe.address().port;
await new Promise(resolve => portProbe.close(resolve));
const base = "http://127.0.0.1:" + port;
const server = spawn(py, ["-m", "visual_situation", "--config", config, "--port", String(port)],
  {env, windowsHide: true, stdio: "inherit"});
let browser, socket;

async function waitFor(check, reason, timeout = 25_000) {
  const expires = Date.now() + timeout;
  while (Date.now() < expires) {
    const value = await check().catch(() => null);
    if (value) return value;
    await delay(120);
  }
  throw new Error(reason);
}

try {
  await waitFor(async () => (await fetch(base + "/health")).ok, "Server did not start");
  browser = spawn(resolve(chromium), [
    "--headless", "--disable-gpu", "--no-first-run", "--remote-debugging-port=0",
    "--user-data-dir=" + join(work, "profile"), "about:blank"
  ], {windowsHide: true, stdio: "ignore"});
  const debugPort = await waitFor(async () => {
    const data = await readFile(join(work, "profile", "DevToolsActivePort"), "utf8");
    return Number(data.split(/\r?\n/)[0]);
  }, "Browser debugging endpoint did not start");
  const targets = await (await fetch("http://127.0.0.1:" + debugPort + "/json/list")).json();
  socket = new WebSocket(targets.find(target => target.type === "page").webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    socket.addEventListener("open", resolve, {once:true});
    socket.addEventListener("error", reject, {once:true});
  });
  let id = 0;
  const requests = new Map(), errors = [];
  socket.addEventListener("message", message => {
    const data = JSON.parse(message.data);
    if (data.method === "Runtime.exceptionThrown") errors.push(data.params.exceptionDetails);
    if (data.id && requests.has(data.id)) {
      const pending = requests.get(data.id);
      requests.delete(data.id);
      if (data.error) pending.reject(data.error);
      else pending.resolve(data.result);
    }
  });
  function cdp(method, params = {}) {
    const key = ++id;
    return new Promise((resolve, reject) => {
      requests.set(key, {resolve, reject});
      socket.send(JSON.stringify({id:key,method,params}));
    });
  }
  async function evaluate(expression) {
    return (await cdp("Runtime.evaluate", {expression, returnByValue: true})).result.value;
  }
  await cdp("Page.enable");
  await cdp("Runtime.enable");
  await cdp("Emulation.setDeviceMetricsOverride", {width: 1280, height: 960, deviceScaleFactor: 1, mobile: false});
  await cdp("Page.navigate",{url:base});
  await waitFor(() => evaluate("document.getElementById('model')?.options.length === 4 && !document.getElementById('start').disabled"),
    "Dashboard could not load model settings");
  await evaluate("document.getElementById('label-name').value='qa'; document.getElementById('prompts').value='a dark screenshot'; document.getElementById('label').requestSubmit()");
  await waitFor(async () => (await (await fetch(base + "/config")).json()).labels.some(label => label.label === "qa"),
    "Dashboard could not register a new prompt");
  await evaluate("document.getElementById('start').click()");
  await waitFor(() => evaluate("document.getElementById('status').classList.contains('live') && document.getElementById('preview').naturalWidth > 0"),
    "Dashboard failed to start capture or display the video");
  await waitFor(() => evaluate("document.getElementById('scores').querySelector('meter') && document.getElementById('events').querySelector('time') ? true : false"),
    "Dashboard did not display real model results and events");
  const desktop = await cdp("Page.captureScreenshot",{format:"png"});
  await writeFile(join(work,"desktop.png"), Buffer.from(desktop.data,"base64"));
  await cdp("Emulation.setDeviceMetricsOverride", {width: 390, height: 840, deviceScaleFactor: 1, mobile: true});
  await delay(250);
  assert.equal(await evaluate("document.documentElement.scrollWidth <= innerWidth"), true);
  const mobile = await cdp("Page.captureScreenshot",{format:"png"});
  await writeFile(join(work,"mobile.png"), Buffer.from(mobile.data,"base64"));
  await evaluate("document.getElementById('stop').click()");
  await waitFor(() => evaluate("!document.getElementById('status').classList.contains('live') && document.getElementById('preview').hidden"),
    "Dashboard failed to stop capture");
  assert.equal(errors.length,0,JSON.stringify(errors));
  console.log("Dashboard smoke test passed. Screenshots:", work);
} finally {
  socket?.close();
  browser?.kill();
  server.kill();
}
