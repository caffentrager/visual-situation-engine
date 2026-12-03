/* Node.js 22+ or a same-origin browser console. */
export async function analyze(blob, {base = "http://127.0.0.1:8765", token} = {}) {
  const headers = {"Content-Type": blob.type || "application/octet-stream"};
  if (token) headers.Authorization = "Bearer " + token;
  const response = await fetch(base + "/analyze", {method: "POST", headers, body: blob});
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}

export async function subscribe({base = "http://127.0.0.1:8765", token, after = 0,
    onEvent = console.log} = {}) {
  const health = await (await fetch(base + "/health")).json();
  const url = new URL("/ws/events", base);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  url.searchParams.set("after", after);
  const socket = new WebSocket(url);
  socket.addEventListener("open", () => {
    if (health.auth_required) socket.send(JSON.stringify({token}));
  });
  socket.addEventListener("message", event => onEvent(JSON.parse(event.data)));
  return socket;
}
