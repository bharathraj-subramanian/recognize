"""Live challenge recorder for the dashboard: records ~9 s of camera and microphone in the browser while it shows the
challenge (read the digits, then look in the asked direction), and hands the clip to Python. Uses Streamlit's own
two-way component API, so nothing else is installed. The camera can be chosen (a phone linked as a webcam is often the
browser's default) and the choice is remembered in this browser."""
from __future__ import annotations

import base64

import streamlit as st

HTML = """
<div class="lr">
  <div class="prompt" aria-live="assertive"></div>
  <video class="preview" autoplay muted playsinline></video>
  <div class="bar">
    <button class="start" type="button">Start camera</button>
    <select class="cam" hidden aria-label="Camera"></select>
    <button class="rec" type="button" disabled>Record (9 s)</button>
  </div>
  <p class="status" aria-live="polite"></p>
</div>
"""

CSS = """
.lr { display: grid; gap: 8px; font-family: inherit; }
.prompt { min-height: 1.6em; font-size: 1.6rem; font-weight: 600; }
.preview { width: 100%; max-width: 480px; aspect-ratio: 4 / 3; background: #111; border-radius: 6px; transform: scaleX(-1); }
.bar { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
button, select { font: inherit; padding: 6px 12px; border-radius: 6px; border: 1px solid rgba(128, 128, 128, 0.5);
  background: transparent; color: inherit; cursor: pointer; }
button:disabled { opacity: 0.5; cursor: default; }
.status { margin: 0; font-size: 0.875rem; opacity: 0.8; }
"""

JS = """
export default function (component) {
  const { data, setStateValue, parentElement } = component;
  const $ = (s) => parentElement.querySelector(s);
  const video = $(".preview"), prompt = $(".prompt"), sel = $(".cam"), startBtn = $(".start"), recBtn = $(".rec"), status = $(".status");
  const ARROW = { left: "\\u2190", right: "\\u2192", up: "\\u2191", down: "\\u2193" };
  const say = (t) => { status.textContent = t; };
  // The camera lives on the element, not in this function, so a rerun that calls this function again keeps it.
  const host = $(".lr");
  const release = () => { if (host._stream) host._stream.getTracks().forEach((t) => t.stop()); host._stream = null; };
  const live = () => host._stream && host._stream.getVideoTracks().some((t) => t.readyState === "live");
  if (!host._watch) host._watch = setInterval(() => {   // recorder left the page (challenge closed): camera off
    if (!host.isConnected) { release(); clearInterval(host._watch); }
  }, 1000);

  async function open(deviceId) {
    release();
    const size = { width: 640, height: 480 };
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: deviceId ? { ...size, deviceId: { exact: deviceId } } : size });
    } catch (e) {
      if (deviceId) return open(null);   // the remembered camera is gone: use the default one
      say("Camera or microphone blocked (" + e.name + "). Allow both for this site in the browser's settings.");
      return;
    }
    host._stream = stream;
    video.srcObject = stream;
    const current = stream.getVideoTracks()[0].getSettings().deviceId;
    const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    sel.replaceChildren(...cams.map((c, i) => {
      const o = document.createElement("option");
      o.value = c.deviceId; o.textContent = c.label || "Camera " + (i + 1); o.selected = c.deviceId === current;
      return o;
    }));
    sel.hidden = cams.length < 2;
    try { localStorage.setItem("idv-camera", current); } catch (e) { /* storage blocked: nothing to remember */ }
    recBtn.disabled = false;
    say("Camera ready. Press Record when the person's face fills the frame.");
  }

  const saved = () => { try { return localStorage.getItem("idv-camera"); } catch (e) { return null; } };
  startBtn.onclick = () => open(saved());
  sel.onchange = () => open(sel.value);
  recBtn.onclick = async () => {
    // A camera track can end on its own (another app takes the camera, the browser drops a background track); a take
    // without video is useless, so reopen the camera first instead of recording sound only.
    if (!live()) await open(sel.value || saved());
    if (!live()) { say("The camera could not be started. Check that no other app is using it, then press Start camera."); return; }
    const stream = host._stream;
    const type = ["video/webm;codecs=vp8,opus", "video/webm"].find((t) => MediaRecorder.isTypeSupported(t));
    const rec = new MediaRecorder(stream, type ? { mimeType: type, videoBitsPerSecond: 800000 } : {});
    const parts = [];
    rec.ondataavailable = (e) => { if (e.data.size) parts.push(e.data); };
    rec.onstop = () => {
      prompt.textContent = "";
      release();                         // camera light off once the take is done
      video.srcObject = null;
      say("Sending the recording...");
      const r = new FileReader();
      r.onload = () => { setStateValue("video", String(r.result).split(",")[1]); say("Recorded. Score the case below; to record again, press Start camera."); };
      r.readAsDataURL(new Blob(parts, { type: "video/webm" }));
    };
    recBtn.disabled = true;
    rec.start(250);
    say("Recording...");
    prompt.textContent = "Read aloud: " + data.digits.split("").join(" ");
    setTimeout(() => { prompt.textContent = "Now look " + data.direction + " " + ARROW[data.direction]; }, 5000);
    setTimeout(() => rec.stop(), 9000);
  };
}
"""

_recorder = st.components.v2.component("idv_live_recorder", html=HTML, css=CSS, js=JS)


def live_recorder(digits: str, direction: str, key: str) -> bytes | None:
    """Mount the recorder for one challenge; returns the recorded WebM clip once the person has recorded, else None."""
    res = _recorder(data={"digits": digits, "direction": direction}, key=key, on_video_change=lambda: None)
    b64 = getattr(res, "video", None)
    return base64.b64decode(b64) if b64 else None
