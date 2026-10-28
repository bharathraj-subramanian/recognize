import "@fontsource-variable/archivo/wdth.css";
import "@fontsource/source-sans-3/400.css";
import "@fontsource/source-sans-3/600.css";
import "@fontsource/jetbrains-mono/400.css";
import "@fontsource/jetbrains-mono/500.css";
import "@phosphor-icons/web/regular";
import "./style.css";
import * as d3 from "d3";

import P from "./data/params.json";
import ORIENT from "./data/orientation.json";
import VOICE from "./data/voice.json";
import TAMPER from "./data/tamper.json";
import FWEIGHTS from "./data/fuser_weights.json";
import FMETRICS from "./data/fuser_metrics.json";
import BENCH from "./data/benchmark.json";
import RULES from "./data/rules.json";
import FPROBE from "./data/face_probe.json";
import FMATCH from "./data/face_match.json";
import GPT from "./data/chatgpt.json";
import SAMPLES from "./data/sample_run.json";
import AUDIT from "./data/audit.json";

document.documentElement.classList.add("js");
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const pct = d3.format(".1%"), pct0 = d3.format(".0%"), f2 = d3.format(".2f"), auc = d3.format(".3~f");
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  for (const k of kids) e.append(k);
  return e;
};
const icon = (name) => el("i", { class: `ph ph-${name}`, "aria-hidden": "true" });
const $ = (s) => document.querySelector(s);

/* ---------- security-print rosette behind the hero (canvas: decorative, drawn once per size/theme) ---------- */
function guilloche() {
  const c = $("#guilloche"), r = c.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
  c.width = r.width * dpr; c.height = r.height * dpr;
  const g = c.getContext("2d"); g.scale(dpr, dpr); g.strokeStyle = css("--guil"); g.lineWidth = 1;
  const cx = r.width * 0.8, cy = r.height * 0.52, R = Math.min(r.width, r.height * 1.7) * 0.42;
  for (let k = 0; k < 16; k++) {
    g.beginPath();
    for (let t = 0; t <= Math.PI * 2 + 0.01; t += 0.004) {
      const rr = R * (0.6 + 0.08 * Math.sin(19 * t + k * 0.42) + 0.035 * Math.cos(6 * t - k)) + k * 2.4;
      const x = cx + rr * Math.cos(t), y = cy + rr * 0.7 * Math.sin(t);
      t === 0 ? g.moveTo(x, y) : g.lineTo(x, y);
    }
    g.stroke();
  }
}

/* ---------- live MRZ: ICAO 9303 TD3, 7-3-1 weights, same rules as idv/mrz.py ---------- */
const SPEC = "T1234567<9IND0001018M3503111<<<<<<<<<<<<<<<8";
const W = [7, 3, 1];
const val = (ch) => (/\d/.test(ch) ? +ch : ch === "<" ? 0 : /[A-Z]/.test(ch) ? ch.charCodeAt(0) - 55 : NaN);
const cd = (s) => [...s].reduce((a, ch, i) => a + val(ch) * W[i % 3], 0) % 10;
const okd = (s, d) => (/\d/.test(d) ? cd(s) === +d : d === "<" && /^<*$/.test(s));
function checkMrz() {
  const l = $("#mrz2").value.toUpperCase().replace(/\s/g, "");
  const out = $("#mrzOut"), v = $("#mrzVerdict");
  out.replaceChildren(); v.replaceChildren();
  if (l.length !== 44 || /[^A-Z0-9<]/.test(l)) {
    out.append(el("span", { class: "chip mute" }, `${l.length} of 44 characters`));
    v.append("Not a valid MRZ shape. The dashboard shows it as unreadable and asks for the lines to be typed; it is never treated as a forgery.");
    return;
  }
  const parts = [["Passport no.", l.slice(0, 9), l[9]], ["Birth date", l.slice(13, 19), l[19]], ["Expiry", l.slice(21, 27), l[27]],
    ["Personal no.", l.slice(28, 42), l[42]], ["Composite", l.slice(0, 10) + l.slice(13, 20) + l.slice(21, 43), l[43]]];
  let bad = 0;
  for (const [name, s, d] of parts) { const ok = okd(s, d); bad += !ok; out.append(el("span", { class: `chip ${ok ? "ok" : "bad"}` }, `${name} ${ok ? "ok" : "fails"}`)); }
  if (!bad) v.append("All five check digits pass, and the expiry (2035) is in the future: no rule fires.");
  else v.append(el("b", {}, `${bad} check digit${bad > 1 ? "s" : ""} ${bad > 1 ? "fail" : "fails"}. `),
    "Typed by the reviewer: rule R1, risk at least 85. Read from a photo by OCR: rule R9, risk at least 40, because one misread character does the same.");
}
$("#mrz2").addEventListener("input", checkMrz);
$("#mrzReset").addEventListener("click", () => { $("#mrz2").value = SPEC; checkMrz(); });
checkMrz();

/* ---------- inputs ---------- */
const L = P.limits, V = P.validation;
const INPUTS = [
  ["camera", "Selfie photo", L.selfie, ["Checked for AI generation, pixel by pixel and by its metadata", "Matched against the face on the ID", "Kept as a face vector only when a name or number is claimed"], "print"],
  ["identification-card", "ID card photo", L.document, ["Portrait matched against the selfie", "Aadhaar Secure QR signature, ID number rules, name and validity by OCR", "Passport MRZ check digits"], ""],
  ["video-camera", "Selfie video", L.video, [`${P.face.video_frames} frames scored for AI generation`, "Head turn checked against the challenge", "Its audio is used for the voice checks"], "accent"],
  ["microphone", "Voice recording", L.audio, ["Synthetic-voice check on 4 s windows", "The six challenge digits, transcribed", `At least ${V.min_speech_s} s of speech, or no voice check`], ""],
  ["keyboard", "Typed by the reviewer", null, ["MRZ lines from the passport", "Claimed name and document number", "A random challenge: 6 digits and a head direction"], "print"],
];
for (const [ic, title, lim, uses, tone] of INPUTS) {
  const c = el("article", { class: `cell rise ${tone}` });
  c.append(el("div", { class: "cell-head" }, icon(ic), el("h3", {}, title)));
  if (lim) c.append(el("p", { class: "types" }, `${lim.types.join(" ").toUpperCase()} · up to ${lim.mb} MB${lim.seconds ? `, ${lim.seconds} s` : ""}`));
  else c.append(el("p", { class: "types" }, `Challenge valid ${P.challenge.upload_window_s / 60} min for uploads, single use`));
  const ul = el("ul"); uses.forEach((u) => ul.append(el("li", {}, u))); c.append(ul);
  $("#inputs").append(c);
}

/* ---------- explorer: every check, with its numbers from the code ---------- */
const F = P.face, VO = P.voice, DO = P.document, FU = P.fusion, CH = P.challenge;
const EX = [
  { id: "upload", icon: "files", tab: "Upload checks",
    lead: "Uploads are untrusted. Each file is checked before anything is scored, and the result tells the reviewer what to fix. A rejected file disables the Score button.",
    flow: ["Allowed type and size", "Decode test (Pillow, ffprobe with a 15 s timeout)", "Length limit", "Quality findings", "Which kinds of evidence will count"],
    specs: [[`${V.min_side_px} px`, "Shortest side of a photo before it is called small"], [`${V.sharpness_warn}`, "Sharpness warning (Laplacian variance)"],
      [`${V.dark} to ${V.bright}`, "Mean grey level for good exposure"], [pct0(V.min_face_height), "Minimum face height in the frame"],
      [`${V.min_video_side_px} px`, "Shortest side of a video"], [`${pct0(V.min_face_frames)} of ${V.video_frames}`, "Sampled video frames that must show a face"],
      [`${V.min_speech_s} s`, "Speech needed for the voice checks (Silero VAD)"], ["1%", "Clipped samples before the audio is called distorted"]],
    notes: ["Files are written under fixed names (selfie.jpg, never the uploaded name) in a temporary folder that is always deleted after scoring.", "Validation results are cached by file content and hold no media, so re-running the page repeats nothing."],
    files: ["idv/uploads.py", "idv/validation.py", "idv/quality.py"] },
  { id: "find", icon: "scan-smiley", tab: "Finding faces",
    lead: "Faces are found at any angle: sideways phone photos, upside-down cards, tilted heads. This runs before every face check.",
    flow: ["Apply the phone's orientation tag", `Shrink to ${F.max_side} px`, "Try upright first", "Search in 45° steps", "Orientation head picks the upright candidate", "Level the eye line, twice", "Keep the largest face"],
    specs: [[F.turns.join(" "), "Rotations tried, in this order"], [`p ≥ ${F.upright_p}`, "Upright at 0° stops the search early"],
      [pct(d3.mean(ORIENT.filter((d) => d.version === "Current"), (d) => d.accuracy)), "Faces found and turned upright, 316 faces at 10 angles"],
      ["MTCNN", "Detector, with 5 landmarks per face"]],
    notes: ["The orientation head is a 4-class linear model on CLIP features, trained on detector crops at random angles.", "Detector landmarks assume an upright face, so geometry alone cannot tell upright from upside down; that is why a learned head decides."],
    files: ["idv/workers/face.py (detect)", "eval/train_orientation.py"] },
  { id: "match", icon: "user-switch", tab: "Matching faces",
    lead: "Is the selfie the person on the ID? Both faces become 512-number vectors and are compared by cosine similarity.",
    flow: ["5 landmarks", "Align to the ArcFace template, 112 × 112 px", "ArcFace R50 vector", "Cosine with the ID portrait", "Weigh by the selfie's quality"],
    specs: [[`${F.match}`, "Match threshold"], [`${FMATCH.impostor_1e4}`, `Score that 1 in 10,000 of ${FMATCH.impostor_pairs.toLocaleString("en")} different-person pairs exceed`],
      [`${f2(FMATCH.genuine_low)} to ${f2(FMATCH.genuine_high)}`, "Real selfie and ID pairs of the team"], [`< ${FU.min_quality}`, "Selfie quality at which a mismatch is 'could not tell'"],
      [`${F.fallback_match}`, "Threshold of the FaceNet fallback, used when ArcFace is missing"]],
    notes: ["Face quality = crop sharpness and exposure × face size (full at 25% of the height) × detector confidence.", "The photo signed into an Aadhaar QR is matched the same way, with its own measured quality."],
    files: ["idv/workers/face.py (embed)", "idv/workers/consistency.py"] },
  { id: "ai", icon: "robot", tab: "AI images",
    lead: "Two independent ways to spot an AI-made image: what the file says about itself, and what the pixels look like.",
    flow: ["Read only the metadata, never the pixels", "IPTC source type, C2PA manifest, generator tags", "If declared: rule R2 and name the maker", "Face crop, 35% margin, capped at 160 px", `CLIP ViT-L/14, layers ${F.probe_layers.join(", ")}`, "Linear head with calibration", "Probability × input quality"],
    specs: [["R2 ≥ 90", "A file that declares AI generation"], [P.metadata.c2pa_makers.join(", "), "Makers named from the C2PA signature"],
      [`${F.probe_sources} sources`, "Real and generated faces the head was trained on, clean and degraded"], [auc(FPROBE[0].auc), "AUC on a generator it never saw (DALL-E 2)"],
      [`p ≥ ${FU.strong_p}, q ≥ ${FU.strong_q}`, "One sure detector sends the case to review (R8)"], ["0.7 mean + 0.3 max", `Video: ${F.video_frames} frames combined`]],
    notes: ["Only metadata segments are searched: random compressed pixels contain short words like 'flux' in about 2% of 4 MB files.", `Generator names searched: ${P.metadata.generator_words.join(", ")}.`],
    files: ["idv/workers/metadata.py", "idv/workers/face.py (classify_generated)", "colab/feat_faces.py", "colab/train_faces.py"] },
  { id: "voice", icon: "waveform", tab: "Voice",
    lead: "Is the voice a real person or a cloned, text-to-speech voice? Scored in short windows so the reviewer sees where.",
    flow: [`Decode to ${VO.rate / 1000} kHz mono`, "Silero VAD finds speech", `≥ ${VO.min_speech_s} s of speech or skip`, `${VO.window_s} s windows, ${VO.hop_s} s apart, half of it speech`, `XLS-R, layer ${VO.probe_layer}`, "Linear probe", "Speech-weighted mean", "Flagged spans"],
    specs: [[`${VO.probe_sources} datasets`, "Training data, each as clean, noisy and codec copies"], [pct(d3.mean(VOICE.filter((d) => d.sealed), (d) => d.probe_accuracy)), "Accuracy on ASVspoof 5, never trained on"],
      [`${VO.duplicate}`, "Speaker vector similarity for 'same voice' (WavLM)"], [`first ${VO.speaker_cap_s} s`, "Audio used for the speaker vector, only when there is speech"],
      ["Whisper base", "Transcribes the spoken challenge digits"]],
    notes: ["Voice quality combines speech length (full at 6 s) and a rough signal-to-noise ratio (full at 25 dB).", "A recording with no speech gives no voice check and stores no voice vector."],
    files: ["idv/workers/voice.py", "colab/feat_voice.py", "colab/train_voice_multi.py"] },
  { id: "doc", icon: "qr-code", tab: "Documents",
    lead: "Aadhaar can be proven genuine offline from its signed QR code. Every other card gets consistency checks read by OCR.",
    flow: ["Find the QR (straightened, enlarged, binarised copies)", "Big number → gzip → fields, JPEG2000 photo, 256-byte signature", `RSA-2048 SHA-256 check, ${DO.uidai_certs} UIDAI certificates`, "OCR the card (EasyOCR)", "Card type", "Number rules, name, validity, MRZ"],
    specs: [[`${DO.min_ocr_conf}`, "OCR confidence below which a field 'could not tell'"], [`${DO.name_match}`, "Name similarity to count as found; initials match"],
      ["R1 ≥ 85", "Invalid UIDAI signature, or a typed MRZ that fails"], ["R9 ≥ 40", "A number or MRZ read from the photo that breaks its check digit"],
      ["R7 ≥ 60", "Expired card"]],
    notes: ["Aadhaar: Verhoeff check digit. PAN: pattern, and the 5th letter is an initial of the claimed name. Licence: state code and year. Voter ID: EPIC pattern.",
      "Validity is the latest date on a 'valid till' line; birth and issue dates are never read as expiry.",
      `The name is judged with the confidence of its own line when that line resembles the claimed name (≥ ${DO.name_line_min}).`,
      "Stored: verdicts and masked numbers only. No name, address, photo or full number read from a card is kept."],
    files: ["idv/workers/idcard.py", "idv/mrz.py", "idv/workers/document.py"] },
  { id: "challenge", icon: "dice-five", tab: "Live challenge",
    lead: "A fresh random request defeats replays: an old recording cannot know today's digits or direction.",
    flow: ["6 random digits and left or right", "HMAC-SHA256 signed token", "Person records the answer", "Whisper transcript", "Number words and any script's digits normalised", "Head yaw from nose and eyes", "Marked used"],
    specs: [[`${CH.live_seconds} s / ${CH.upload_window_s / 60} min`, "Valid for live capture / for uploads"], [`${CH.min_asr_conf}`, "Speech recognition confidence for a wrong answer to count"],
      ["0.25", "Yaw change that counts as a head turn, over at least 3 face frames"], ["R3 ≥ 80", "A clearly wrong answer or turn"]],
    notes: ["Nothing heard, or a face in too few frames, is 'could not tell', never a failure.", "The code must appear in the transcript in order, so 'I am going to read 4 8 1 9 0 2' passes."],
    files: ["idv/session.py", "idv/workers/consistency.py", "idv/uploads.py"] },
  { id: "dup", icon: "fingerprint-simple", tab: "Duplicates",
    lead: "One face or voice under several identities is the sign of a synthetic identity. Only compared when a name or number is claimed.",
    flow: ["Claimed name or number?", "Normalise: number to letters and digits, name to sorted words", "Compare face and voice vectors on file", "A field that differs on both sides", "Rule R5"],
    specs: [[`${F.duplicate}`, "Face similarity for the same face"], [`${VO.duplicate}`, "Voice similarity for the same voice"], ["R5 ≥ 70", "A policy decision, labelled as such"]],
    notes: ["Without a claimed identity nothing is compared and nothing is stored, so someone re-submitting their own photos is never flagged."],
    files: ["idv/store.py", "idv/pipeline.py"] },
  { id: "score", icon: "scales", tab: "Scoring",
    lead: "Rules first, then a calibrated score from all the evidence, then a band. Nothing is rejected automatically.",
    flow: ["Each check gives a log-likelihood ratio", "× input quality", `Clip to ±${FU.clip}`, "Fraud signal and reassurance weighted apart", "Logistic fuser with a fixed prior", "Isotonic calibration", "Highest rule floor wins", "Band"],
    specs: [[`< ${FU.bands[0]}`, "Approve"], [`${FU.bands[0]} to ${FU.bands[1] - 1}`, "Review"], [`≥ ${FU.bands[1]}`, "Reject recommended"],
      [`${FU.min_modalities} kinds`, `Usable evidence needed (quality ≥ ${FU.min_quality}, |LLR| ≥ ${FU.min_evidence}), unless a rule fires`]],
    notes: [`The fuser has ${FU.slots} evidence slots with non-negative weights, so evidence of fraud can never lower risk.`, "A missing modality adds nothing: the score stays at the prior instead of guessing."],
    files: ["idv/fusion.py", "idv/rules.py", "eval/train_fuser.py"] },
  { id: "explain", icon: "chat-text", tab: "Explanation and privacy",
    lead: "Every sentence the reviewer reads comes from an evidence record and names it. The reviewer decides, with a reason.",
    flow: ["A template per check", "Ranked by influence", "Up to 6 sentences", "Each cites its check", "Uncited sentences dropped", "Verdict with a reason code", "Audit log"],
    specs: [["Deleted", "Uploaded files, after scoring"], ["Masked", "Document numbers in stored checks"], ["Claimed only", "Face and voice vectors are kept only for a claimed identity"], ["localhost", "Where the dashboard listens; there is no login yet"]],
    notes: ["Low-quality input is said out loud: '... so this is weak evidence'.", "An undecided case lists what to add: a selfie, the ID photo, a voice clip or video."],
    files: ["idv/explain.py", "idv/store.py", "app.py"] },
];
const exTabs = $("#exTabs"), exPanel = $("#exPanel");
function showEx(i) {
  [...exTabs.children].forEach((b, j) => { b.setAttribute("aria-selected", i === j); b.tabIndex = i === j ? 0 : -1; });
  const x = EX[i];
  exPanel.setAttribute("aria-labelledby", `ex-${x.id}`);
  const flow = el("ol", { class: "flow", "aria-label": "Steps in order" }); x.flow.forEach((s) => flow.append(el("li", {}, el("span", {}, s))));
  const specs = el("div", { class: "specs" }); x.specs.forEach(([v, t]) => specs.append(el("div", { class: "spec" }, el("b", { class: "tnum" }, v), el("span", {}, t))));
  const notes = el("ul"); x.notes.forEach((n) => notes.append(el("li", {}, n)));
  const files = el("div", { class: "files" }); x.files.forEach((f) => files.append(el("code", {}, f)));
  exPanel.replaceChildren(el("h3", {}, x.tab), el("p", {}, x.lead), flow, specs,
    el("div", { class: "ex-cols" }, el("div", {}, el("b", {}, "Details"), notes), el("div", {}, el("b", {}, "Code"), files)));
}
EX.forEach((x, i) => {
  const b = el("button", { class: "ex-tab", role: "tab", id: `ex-${x.id}`, "aria-controls": "exPanel", type: "button" }, icon(x.icon), x.tab);
  b.addEventListener("click", () => showEx(i));
  b.addEventListener("keydown", (e) => {
    const d = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key];
    if (d) { e.preventDefault(); const n = (i + d + EX.length) % EX.length; showEx(n); exTabs.children[n].focus(); }
  });
  exTabs.append(b);
});
showEx(0);

/* ---------- ChatGPT lanes: each image's detector score on one 0-1 scale ---------- */
function drawScale(box, p) {
  const w = box.clientWidth || 300, x = d3.scaleLinear([0, 1], [4, w - 4]);
  const svg = d3.create("svg").attr("viewBox", `0 0 ${w} 30`).attr("role", "img").attr("aria-label", `Detector probability ${f2(p)}`);
  svg.append("line").attr("x1", x(0)).attr("x2", x(1)).attr("y1", 12).attr("y2", 12).attr("stroke", css("--line")).attr("stroke-width", 2);
  for (const [v, t] of [[0.5, "0.5 cut-off"], [FU.strong_p, "0.9 R8"]]) {
    svg.append("line").attr("x1", x(v)).attr("x2", x(v)).attr("y1", 5).attr("y2", 19).attr("stroke", css("--ink-2")).attr("stroke-dasharray", "2 2");
    svg.append("text").attr("x", x(v)).attr("y", 29).attr("text-anchor", "middle").text(t);
  }
  svg.append("circle").attr("cx", x(p)).attr("cy", 12).attr("r", 6).attr("fill", css("--accent"));
  svg.append("text").attr("x", x(p)).attr("y", 3).attr("text-anchor", "middle").style("font-weight", 700).style("fill", css("--ink")).text(f2(p));
  box.replaceChildren(svg.node());
}
function drawLanes() {
  for (const [lane, kind] of [["#laneKept", "kept"], ["#laneStripped", "stripped"]]) {
    const rows = $(`${lane} .lane-rows`); rows.replaceChildren();
    for (const g of GPT.filter((d) => d.label === kind)) {
      const sc = el("div", { class: "scale" });
      rows.append(el("div", { class: "g-row" }, el("b", {}, g.image), sc,
        el("span", { class: `chip ${g.result.startsWith("Reject") ? "ok" : "warn"}`, style: "justify-self:start" }, g.result),
        el("span", { class: "cap" }, `Caught by ${g.caught_by}. Face ${g.face}.`)));
      drawScale(sc, g.p);
    }
  }
}
drawLanes();

/* ---------- rules simulator ---------- */
const SCEN = { R1: "Aadhaar QR signature invalid, or a typed MRZ fails", R2: "The image declares itself AI-made", R3: "Wrong digits spoken, or the head turned the wrong way",
  R4: "A good selfie does not match the ID", R5: "This face is on file under another identity", R6: "The card or signed QR shows another name",
  R7: "The card has expired", R8: "The AI-face or voice detector is very sure", R9: "An ID number read from the photo breaks its check digit" };
const tog = $("#toggles");
RULES.forEach((r) => {
  const cb = el("input", { type: "checkbox", value: r.rule, id: `rule-${r.rule}` });
  tog.append(el("label", { class: "tg", for: `rule-${r.rule}` }, cb,
    el("span", {}, el("b", {}, `${r.rule}  ${SCEN[r.rule]}`), el("small", {}, r.name + (r.policy ? " (policy, not fraud)" : ""))),
    el("span", { class: "fl tnum" }, `≥ ${r.floor}`)));
});
const meter = $("#meter");
[[0, FU.bands[0], "Approve", "--ok"], [FU.bands[0], FU.bands[1], "Review", "--warn"], [FU.bands[1], 100, "Reject recommended", "--bad"]].forEach(([a, b, t, c], i) => {
  const z = el("div", { class: "zone" }, t);
  Object.assign(z.style, { left: `${a}%`, width: `${b - a}%`, background: `color-mix(in srgb, var(${c}) 18%, transparent)`, color: `var(${c})`,
    borderRadius: i === 0 ? "6px 0 0 6px" : i === 2 ? "0 6px 6px 0" : "0" });
  meter.append(z);
});
const needle = el("div", { class: "needle" }); meter.append(needle);
function sim() {
  const on = [...tog.querySelectorAll("input:checked")].map((c) => RULES.find((r) => r.rule === c.value));
  const few = $("#fewEvidence").checked, floor = d3.max(on, (r) => r.floor) ?? 0, top = on.find((r) => r.floor === floor);
  const band = $("#band"), why = $("#why"), big = $("#floor");
  needle.style.left = `calc(${floor}% - 1.5px)`; needle.style.opacity = on.length ? 1 : 0.25;
  why.replaceChildren();
  if (!on.length) {
    big.textContent = "none"; band.className = "chip mute"; band.textContent = few ? "insufficient evidence" : "no rule fired";
    why.append(few ? "No rule fired and there is too little to weigh, so the case abstains and lists what to add."
      : "No minimum. The calibrated score alone sets the risk, so a clean case usually lands in approve.");
    return;
  }
  big.textContent = `≥ ${floor}`;
  const [cls, name] = floor >= FU.bands[1] ? ["bad", "reject recommended"] : floor >= FU.bands[0] ? ["warn", "review"] : ["ok", "approve"];
  band.className = `chip ${cls}`; band.textContent = name;
  why.append("The highest floor wins: ", el("b", {}, `${top.rule}, ${top.name.toLowerCase()}`), ". ",
    on.length > 1 ? `${on.length} rules fired; floors do not add up. ` : "",
    few ? "A fired rule also overrides abstention. " : "",
    top.policy ? "R5 is shown to the reviewer as a policy decision, not as fraud." : floor <= 40 ? "Review means a person looks: a single detector or a possible misread never rejects on its own." : "The reviewer sees the rule next to the sentence that explains it.");
}
tog.addEventListener("change", sim); $("#fewEvidence").addEventListener("change", sim); sim();

/* ---------- accuracy charts ---------- */
const drawn = {};
const panelsEl = $("#accPanels"), tabsEl = $("#accTabs");
function panel(id, title, sub, extra) {
  const p = el("div", { class: "panel", id: `acc-${id}`, role: "tabpanel", "aria-labelledby": `tab-${id}` }); p.hidden = true;
  const head = el("div", { class: "panel-head" }, el("div", {}, el("h3", {}, title), el("p", {}, sub)));
  if (extra) head.append(extra);
  p.append(head); panelsEl.append(p); return p;
}
const tipFor = (box) => { const t = el("div", { class: "tip" }); t.hidden = true; box.append(t); return t; };
function placeTip(tip, box, x, y, rows) {
  tip.replaceChildren(...rows.map((r, i) => el("div", i ? {} : { style: "color:var(--ink-2)" }, r))); tip.hidden = false;
  tip.style.left = `${Math.max(0, Math.min(box.clientWidth - tip.offsetWidth, x + 12))}px`; tip.style.top = `${Math.max(0, y - tip.offsetHeight - 8)}px`;
}
function hbars(box, rows, { label, value, color, max = 1, chance, fmt = f2 }) {
  const w = box.clientWidth, rh = 34, m = { t: 6, r: 52, b: chance != null ? 28 : 6 };
  const svg = d3.create("svg").attr("role", "img");
  const labels = svg.append("g").selectAll("text").data(rows).join("text").text(label);
  box.replaceChildren(svg.node());
  const lw = Math.min(d3.max(labels.nodes(), (n) => n.getComputedTextLength()) + 14, w * 0.5), h = m.t + rows.length * rh + m.b;
  svg.attr("viewBox", `0 0 ${w} ${h}`).attr("aria-label", rows.map((r) => `${label(r)} ${fmt(value(r))}`).join("; "));
  const x = d3.scaleLinear([0, max], [lw, w - m.r]), y = (i) => m.t + i * rh;
  labels.attr("x", lw - 10).attr("y", (d, i) => y(i) + rh / 2 + 4).attr("text-anchor", "end");
  if (chance != null) {
    svg.append("line").attr("x1", x(chance)).attr("x2", x(chance)).attr("y1", m.t).attr("y2", h - m.b + 4).attr("stroke", css("--ink-2")).attr("stroke-dasharray", "3 3");
    svg.append("g").selectAll("text").data([0, chance, max]).join("text").attr("x", x).attr("y", h - 8).attr("text-anchor", "middle").text((d) => (d === chance ? `${d} chance` : d));
  }
  svg.append("g").selectAll("rect").data(rows).join("rect").attr("x", x(0)).attr("y", (d, i) => y(i) + 9).attr("height", rh - 18).attr("rx", 4)
    .attr("width", (d) => Math.max(0, x(value(d)) - x(0))).attr("fill", color);
  svg.append("g").selectAll("text.v").data(rows).join("text").attr("x", (d) => x(value(d)) + 6).attr("y", (d, i) => y(i) + rh / 2 + 4)
    .style("font-weight", 600).style("fill", css("--ink")).text((d) => fmt(value(d)));
  return { svg, y, rh, m };
}

{ // faces at any angle
  const p = panel("angle", "Faces found at any angle", "316 held-out faces, each rotated to ten angles. Correct means the chosen rotation is within 20° of upright.");
  const box = el("div", { class: "chart" }), lg = el("div", { class: "legend" }); p.append(box, lg,
    el("p", { class: "note" }, "The first version only tried quarter turns and missed faces between them (86.9% at 45°). Searching in 45° steps, choosing with an orientation head and levelling the eyes fixed it."));
  drawn.angle = () => {
    const w = box.clientWidth, h = 280, m = { t: 16, r: 18, b: 36, l: 48 };
    const series = d3.groups(ORIENT, (d) => d.version).map(([k, v]) => [k, v.sort((a, b) => a.angle - b.angle)]);
    const col = [css("--accent"), css("--ink-2")];
    const x = d3.scaleLinear([-150, 270], [m.l, w - m.r]), y = d3.scaleLinear([0.85, 1], [h - m.b, m.t]);
    const svg = d3.create("svg").attr("viewBox", `0 0 ${w} ${h}`).attr("role", "img").attr("aria-label", "Accuracy by rotation angle, current and first version");
    svg.append("g").selectAll("line").data(y.ticks(4)).join("line").attr("x1", m.l).attr("x2", w - m.r).attr("y1", y).attr("y2", y).attr("stroke", css("--line"));
    svg.append("g").selectAll("text").data(y.ticks(4)).join("text").attr("x", m.l - 8).attr("y", (d) => y(d) + 4).attr("text-anchor", "end").text(pct0);
    const xt = series[0][1].map((d) => d.angle);
    svg.append("g").selectAll("text").data(xt.filter((a, i) => w > 560 || i % 2 === 0)).join("text").attr("x", x).attr("y", h - m.b + 18).attr("text-anchor", "middle").text((d) => `${d}°`);
    series.forEach(([, v], i) => {
      svg.append("path").datum(v).attr("fill", "none").attr("stroke", col[i]).attr("stroke-width", i ? 1.5 : 2.5).attr("stroke-dasharray", i ? "4 4" : null)
        .attr("stroke-linejoin", "round").attr("stroke-linecap", "round").attr("d", d3.line((d) => x(d.angle), (d) => y(d.accuracy)));
      svg.append("g").selectAll("circle").data(v).join("circle").attr("cx", (d) => x(d.angle)).attr("cy", (d) => y(d.accuracy)).attr("r", i ? 2.5 : 3.5).attr("fill", col[i]);
    });
    const rule = svg.append("line").attr("stroke", css("--ink-2")).attr("y1", m.t).attr("y2", h - m.b).attr("opacity", 0);
    box.replaceChildren(svg.node()); const tip = tipFor(box);
    svg.on("pointermove", (e) => {
      const [px] = d3.pointer(e); const a = xt.reduce((q, c) => (Math.abs(x(c) - px) < Math.abs(x(q) - px) ? c : q));
      rule.attr("x1", x(a)).attr("x2", x(a)).attr("opacity", 0.4);
      placeTip(tip, box, x(a), y(1), [`${a}° rotation`, ...series.map(([k, v]) => `${k}: ${pct(v.find((d) => d.angle === a).accuracy)}`)]);
    }).on("pointerleave", () => { tip.hidden = true; rule.attr("opacity", 0); });
    lg.replaceChildren(...series.map(([k, v], i) => { const sw = el("i"); sw.style.background = col[i]; return el("span", {}, sw, `${k}: mean ${pct(d3.mean(v, (d) => d.accuracy))}`); }));
  };
}
{ // voice heatmap
  const modes = [["probe_accuracy", "Our model"], ["original_accuracy", "Original model"], ["gain", "Gain"]];
  let mode = modes[0][0];
  const seg = el("div", { class: "seg", role: "group", "aria-label": "Show" });
  modes.forEach(([k, t]) => {
    const b = el("button", { type: "button", "aria-pressed": String(k === mode) }, t);
    b.addEventListener("click", () => { mode = k; [...seg.children].forEach((c) => c.setAttribute("aria-pressed", String(c === b))); drawn.voice(); });
    seg.append(b);
  });
  const p = panel("voice", "Cloned and synthetic voices", "Accuracy at the fixed 0.5 cut-off. Each row is a dataset left out of training; ASVspoof 5 was sealed and never used to choose anything.", seg);
  const box = el("div", { class: "heat" }), lg = el("div", { class: "legend" });
  p.append(box, lg, el("p", { class: "note" }, "Leaving a whole dataset out is the hardest test. On new speakers of datasets it trained on, the previous head scored 90 to 99%. On sealed ASVspoof 5 the ranking stays good (AUC about 0.92), so a deployment should recalibrate the cut-off."));
  const conds = [...new Set(VOICE.map((d) => d.condition))], sets = [...new Set(VOICE.map((d) => d.dataset))];
  drawn.voice = () => {
    const grid = el("div", { class: "heat-grid" }); grid.append(el("div"), ...conds.map((c) => el("div", { class: "ch" }, c)));
    const lo = css("--paper-2"), hi = css("--accent"), bad = css("--bad");
    const ramp = d3.scaleLinear([0.6, 1], [lo, hi]).interpolate(d3.interpolateRgb).clamp(true);
    const gain = (g) => (g >= 0 ? d3.interpolateRgb(lo, hi)(Math.min(g / 0.35, 1)) : d3.interpolateRgb(lo, bad)(Math.min(-g / 0.2, 1)));
    for (const s of sets) {
      grid.append(el("div", { class: "rh" }, s));
      for (const c of conds) {
        const r = VOICE.find((d) => d.dataset === s && d.condition === c), v = mode === "gain" ? r.probe_accuracy - r.original_accuracy : r[mode];
        const bg = mode === "gain" ? gain(v) : ramp(v);
        const cell = el("div", { class: "cell-v", title: `${s}, ${c}` }, mode === "gain" ? `${v >= 0 ? "+" : ""}${d3.format(".1f")(v * 100)}` : pct0(v));
        cell.style.background = bg; cell.style.color = d3.hsl(bg).l < 0.55 ? "#f7faf8" : "#13203a"; // text picked by the cell's own lightness
        grid.append(cell);
      }
    }
    box.replaceChildren(grid);
    const sm = (k) => d3.mean(VOICE.filter((d) => d.sealed), (d) => d[k]);
    lg.replaceChildren(el("span", {}, mode === "gain" ? "Percentage points our probe adds over the original classifier on the same audio. Red: it does worse."
      : `Darker is better. Sealed ASVspoof 5 mean: ${pct(sm(mode))}${mode === "probe_accuracy" ? ` (original model ${pct(sm("original_accuracy"))})` : ""}.`));
  };
}
{ // AI faces
  const p = panel("aiface", "AI-made faces", "A linear head on five CLIP layers, trained on public real and generated faces, clean and degraded. AUC 1.0 separates perfectly; 0.5 is a coin flip.");
  const box = el("div", { class: "chart" }); p.append(box, el("p", { class: "note" }, "It does not catch every unseen generator family, and ChatGPT copies without their label score below the cut-off. A retrain with GPT-image-2 faces was tested and not shipped: it caught fewer of the team's AI samples."));
  drawn.aiface = () => {
    const { svg, rh } = hbars(box, FPROBE, { label: (d) => d.test, value: (d) => d.auc, chance: 0.5, fmt: auc,
      color: (d) => (d.auc < 0.5 ? css("--bad") : /not shipped|Previous/.test(d.test) ? css("--ink-2") : css("--accent")) });
    const tip = tipFor(box);
    svg.on("pointermove", (e) => {
      const [, py] = d3.pointer(e), d = FPROBE[Math.floor((py - 6) / rh)]; if (!d) { tip.hidden = true; return; }
      const [bx, by] = d3.pointer(e, box);
      placeTip(tip, box, bx, by, [d.test, `AUC ${auc(d.auc)}`, ...(d.accuracy != null ? [`Accuracy ${pct(d.accuracy)}`] : []),
        ...(d.caught != null ? [`AI faces caught ${pct0(d.caught)}, real faces flagged ${pct0(d.real_flagged)}`] : [])]);
    }).on("pointerleave", () => { tip.hidden = true; });
  };
}
{ // face match scale
  const p = panel("match", "Is the selfie the person on the ID?", "ArcFace R50 similarity. The threshold sits above what different people reach and below what the same person reaches.");
  const box = el("div", { class: "chart", style: "min-height:160px" }); p.append(box,
    el("p", { class: "note" }, `On ${FMATCH.pairs} real selfie and ID combinations of three people, ArcFace got ${FMATCH.arcface_right} right. The previous FaceNet model got ${FMATCH.facenet_right}: it accepted two different-person pairs and rejected one genuine pair.`));
  drawn.match = () => {
    const w = box.clientWidth, h = 150, x = d3.scaleLinear([0, 0.7], [16, w - 16]);
    const svg = d3.create("svg").attr("viewBox", `0 0 ${w} ${h}`).attr("role", "img").attr("aria-label", "Similarity scale with the different-person range, the same-person range and the threshold");
    svg.append("rect").attr("x", x(0)).attr("width", x(FMATCH.impostor_1e4) - x(0)).attr("y", 52).attr("height", 22).attr("rx", 4).attr("fill", css("--bad")).attr("opacity", 0.18);
    svg.append("rect").attr("x", x(FMATCH.genuine_low)).attr("width", x(FMATCH.genuine_high) - x(FMATCH.genuine_low)).attr("y", 52).attr("height", 22).attr("rx", 4).attr("fill", css("--ok")).attr("opacity", 0.3);
    svg.append("line").attr("x1", x(FMATCH.threshold)).attr("x2", x(FMATCH.threshold)).attr("y1", 30).attr("y2", 96).attr("stroke", css("--ink")).attr("stroke-width", 2);
    const t = (xx, yy, s) => svg.append("text").attr("x", xx).attr("y", yy).attr("text-anchor", "middle").text(s);
    t(x(FMATCH.threshold), 22, `threshold ${FMATCH.threshold}`).style("fill", css("--ink")).style("font-weight", 700);
    t(x(FMATCH.impostor_1e4 / 2), 92, w > 560 ? "different people (99.99% below 0.22)" : "different people");
    t(x((FMATCH.genuine_low + FMATCH.genuine_high) / 2), 92, w > 560 ? `same person: ${f2(FMATCH.genuine_low)} to ${f2(FMATCH.genuine_high)}` : "same person");
    svg.append("line").attr("x1", x(0)).attr("x2", x(0.7)).attr("y1", 112).attr("y2", 112).attr("stroke", css("--line"));
    svg.append("g").selectAll("text").data(d3.range(0, 0.71, 0.1)).join("text").attr("x", x).attr("y", 130).attr("text-anchor", "middle").text((d) => d.toFixed(1));
    box.replaceChildren(svg.node());
  };
}
{ // fusion weights
  const NAMES = { "FACE.IMG.GENERATED": "AI-made face (photo)", "FACE.VIDEO.TEMPORAL": "AI-made face (video)", "VOICE.SPOOF.CLS": "Synthetic voice",
    "DOC.TAMPER.MAP": "Document tampering (simulated only)", "DOC.MRZ.INTEGRITY": "MRZ check digits", "XMODAL.CHALLENGE.DIGITS": "Spoken digits",
    "XMODAL.FACE_MATCH": "Selfie vs ID", "XMODAL.DUPLICATE": "Duplicate identity", "META.PROVENANCE.AI": "Declared AI" };
  const p = panel("fusion", "How much each check moves the score", "The fuser's learned weights: one when a check points to fraud (teal), one when it reassures (grey).");
  const box = el("div", { class: "chart" }); p.append(box, el("p", { class: "note" },
    `Trained on simulated composed cases, since no public dataset pairs one person's face, voice and document. On those: AUC ${f2(FMETRICS.AUC)}, calibration error ${d3.format(".3f")(FMETRICS.ECE)}. This checks the plumbing, not real-world accuracy.`));
  drawn.fusion = () => {
    const rows = [...FWEIGHTS].sort((a, b) => b.risky - a.risky), w = box.clientWidth, rh = 34, top = 6;
    const svg = d3.create("svg").attr("role", "img").attr("aria-label", rows.map((d) => `${NAMES[d.check]}: fraud ${f2(d.risky)}, reassurance ${f2(d.reassuring)}`).join("; "));
    const labels = svg.append("g").selectAll("text").data(rows).join("text").text((d) => NAMES[d.check] ?? d.check);
    box.replaceChildren(svg.node());
    const lw = Math.min(d3.max(labels.nodes(), (n) => n.getComputedTextLength()) + 14, w * 0.5), h = top + rows.length * rh;
    svg.attr("viewBox", `0 0 ${w} ${h}`);
    const x = d3.scaleLinear([0, 1.6], [lw, w - 92]), y = (i) => top + i * rh;
    labels.attr("x", lw - 10).attr("y", (d, i) => y(i) + rh / 2 + 4).attr("text-anchor", "end");
    for (const [k, c, dy] of [["risky", css("--accent"), 8], ["reassuring", css("--ink-2"), 18]])
      svg.append("g").selectAll("rect").data(rows).join("rect").attr("x", x(0)).attr("y", (d, i) => y(i) + dy).attr("height", 8).attr("rx", 3)
        .attr("width", (d) => x(d[k]) - x(0)).attr("fill", c);
    svg.append("g").selectAll("text").data(rows).join("text").attr("x", (d) => x(d.risky) + 6).attr("y", (d, i) => y(i) + rh / 2 + 4)
      .style("fill", css("--ink")).text((d) => `${f2(d.risky)} / ${f2(d.reassuring)}`);
  };
}
{ // dropped detector
  const p = panel("rejected", "A photo-edit detector built and dropped", "CLIP features plus error-level and noise statistics, trained on six public sets of AI-edited images. It works on photos and fails on ID documents.");
  const box = el("div", { class: "chart" }); p.append(box, el("p", { class: "note" },
    `On a document forgery set it never saw it scored at chance and flagged ${pct0(TAMPER.at(-1).real_flagged)} of genuine documents. In this product it would run on ID cards, where it is worse than no check, so it is not used.`));
  drawn.rejected = () => hbars(box, TAMPER, { label: (d) => d.test, value: (d) => d.auc, chance: 0.5, fmt: auc, color: (d) => (d.test.startsWith("ID") ? css("--bad") : css("--ink-2")) });
}
const ACC = [["angle", "Faces at any angle"], ["voice", "Voice"], ["aiface", "AI-made faces"], ["match", "Face match"], ["fusion", "Score weights"], ["rejected", "A dropped detector"]];
let current = "angle";
function showAcc(id) {
  current = id;
  [...tabsEl.children].forEach((b) => { const on = b.dataset.id === id; b.setAttribute("aria-selected", on); b.tabIndex = on ? 0 : -1; });
  [...panelsEl.children].forEach((p) => { p.hidden = p.id !== `acc-${id}`; });
  drawn[id]();
}
ACC.forEach(([id, t], i) => {
  const b = el("button", { class: "tab", role: "tab", type: "button", "data-id": id, id: `tab-${id}`, "aria-controls": `acc-${id}` }, t);
  b.addEventListener("click", () => showAcc(id));
  b.addEventListener("keydown", (e) => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d) { const n = ACC[(i + d + ACC.length) % ACC.length][0]; showAcc(n); $(`#tab-${n}`).focus(); } });
  tabsEl.append(b);
});
showAcc("angle");

/* ---------- real files ---------- */
const correct = SAMPLES.filter((d) => d.verdict === "correct").length;
[[`${correct} of ${SAMPLES.length}`, "handled as expected"], [String(SAMPLES.filter((d) => d.verdict === "fixed").length), "false reject, fixed the same day"],
 [String(GPT.filter((d) => d.caught_by === "provenance").length), "ChatGPT images caught by their label"]]
  .forEach(([v, t]) => $("#realFacts").append(el("div", {}, el("b", { class: "tnum" }, v), el("span", {}, t))));
const VCLS = { correct: "ok", cautious: "mute", fixed: "warn" };
const BAND = { approve: ["ok", "approve"], reject_recommended: ["bad", "reject"], insufficient_evidence: ["mute", "abstain"] };
let vf = "all";
const filt = $("#realFilters");
["all", ...new Set(SAMPLES.map((d) => d.verdict))].forEach((v) => {
  const b = el("button", { class: "tab", type: "button", "aria-pressed": String(v === "all") }, v === "all" ? "All cases" : v[0].toUpperCase() + v.slice(1));
  b.addEventListener("click", () => { vf = v; [...filt.children].forEach((c) => c.setAttribute("aria-pressed", String(c === b))); drawReal(); });
  filt.append(b);
});
function drawReal() {
  const tb = $("#realTable tbody"); tb.replaceChildren();
  for (const d of SAMPLES.filter((s) => vf === "all" || s.verdict === vf)) {
    const [bc, bt] = BAND[d.band];
    tb.append(el("tr", {}, el("td", {}, d.case), el("td", {}, el("span", { class: `chip ${bc}` }, bt)), el("td", { class: "num" }, d.risk ?? "none"),
      el("td", { class: "mono" }, d.rules || "none"), el("td", {}, el("span", { class: `chip ${VCLS[d.verdict]}` }, d.verdict)), el("td", { class: "cap" }, d.note)));
  }
}
drawReal();

/* ---------- engineering ---------- */
const bmax = d3.max(BENCH, (d) => d.per_second);
BENCH.forEach((d) => {
  const fill = el("div", { class: "fill" }); fill.style.width = `${(d.per_second / bmax) * 100}%`;
  $("#bench").append(el("div", { class: "bar-row" }, el("div", {}, d.model, el("div", { class: "cap" }, `${d.unit}${d.gpu_gb ? `, ${d.gpu_gb} GB GPU` : ""}`)),
    el("div", {}, fill), el("div", { class: "v" }, `${d3.format(".1f")(d.per_second)}/s`)));
});
const KNAME = { "false reject": "Genuine people wrongly rejected", "false accept": "Fakes that could slip through", security: "Security", privacy: "Privacy",
  speed: "Speed", maintenance: "Maintenance", tests: "Missing tests", reliability: "Reliability" };
const kmax = d3.max(AUDIT, (d) => d.count);
$("#auditTotal").textContent = d3.sum(AUDIT, (d) => d.count);
[...AUDIT].sort((a, b) => b.count - a.count).forEach((a) => {
  const fill = el("div", { class: `fill${a.kind === "false reject" ? " bad" : ""}` }); fill.style.width = `${(a.count / kmax) * 100}%`;
  $("#audits").append(el("div", { class: "bar-row" }, el("div", {}, KNAME[a.kind]), el("div", {}, fill), el("div", { class: "v" }, String(a.count))));
});

/* ---------- commands ---------- */
[["python -m scripts.pipeline app", "Start the dashboard on localhost:8501. Click Load models now first."],
 ["python -m scripts.pipeline all", "Compile, run every test, load the dashboard headless, seed the demo cases into a throwaway database."],
 ["python -m eval.seed_demo", "Write the six specimen demo cases into data/idv.db."],
 ["python -m eval.train_fuser", "Retrain the score fuser and write its report."],
 ["cd site && npm install && npm run dev", "This website, live-reloading on localhost:5173."],
 ["cd site && npm run data && npm run build", "Rebuild the website's numbers from the project, then the static site in site/dist."]].forEach(([c, t]) => {
  const b = el("button", { type: "button" }, "Copy");
  const code = el("code", {}, c);
  b.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(c); b.textContent = "Copied"; }
    catch { const r = document.createRange(); r.selectNodeContents(code); getSelection().removeAllRanges(); getSelection().addRange(r); b.textContent = "Selected"; }
    setTimeout(() => (b.textContent = "Copy"), 1500);
  });
  $("#cmds").append(el("div", { class: "cmd" }, el("div", {}, code, el("span", {}, t)), b));
});

/* ---------- section reveal, nav state, redraw on resize or theme change ---------- */
document.querySelectorAll("section:not(.hero) .wrap > *, .bars").forEach((e) => e.classList.add("rise"));
const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { rootMargin: "0px 0px -8% 0px" });
document.querySelectorAll(".rise").forEach((e) => io.observe(e));
const links = [...document.querySelectorAll(".nav a")];
const navIo = new IntersectionObserver((es) => es.forEach((e) => {
  if (e.isIntersecting) links.forEach((a) => a.classList.toggle("on", a.getAttribute("href") === `#${e.target.id}`));
}), { rootMargin: "-45% 0px -50% 0px" });
document.querySelectorAll("main section[id]").forEach((s) => navIo.observe(s));
let rt;
const redraw = () => { clearTimeout(rt); rt = setTimeout(() => { guilloche(); drawLanes(); drawn[current](); }, 120); };
addEventListener("resize", redraw);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);
guilloche();
