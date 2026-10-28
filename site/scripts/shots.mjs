// Screenshots of the real dashboard for the website (public/shots). Needs a dashboard running with the six specimen demo
// cases only, so no real person appears:  IDV_DB=<temp db> python -m eval.seed_demo, then streamlit on the given URL.
// Usage: node scripts/shots.mjs [url]     Uses the installed Microsoft Edge (puppeteer-core downloads no browser).
import { mkdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer-core";

const URL = process.argv[2] ?? "http://localhost:8502";
const EDGE = process.env.EDGE ?? "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const OUT = fileURLToPath(new globalThis.URL("../public/shots/", import.meta.url));
await mkdir(OUT, { recursive: true });

const browser = await puppeteer.launch({ executablePath: EDGE, headless: true, defaultViewport: { width: 1360, height: 900, deviceScaleFactor: 2 } });
const page = await browser.newPage();
const waitText = (t) => page.waitForFunction((s) => document.body.innerText.includes(s), { timeout: 60000 }, t);
const shot = async (name, el) => {
  const box = await el.boundingBox();
  await page.screenshot({ path: `${OUT}${name}.png`, clip: { x: box.x, y: box.y, width: box.width, height: Math.min(box.height, 1400) } });
  console.log("saved", name);
};

await page.goto(URL, { waitUntil: "networkidle2" });
await waitText("Case queue");
await waitText("Why");                       // the first case's detail has rendered
await new Promise((r) => setTimeout(r, 2500)); // data grids paint on a canvas after the text
const main = await page.$("section.main, [data-testid='stMain']");
await shot("queue", main);

const [newCase] = await page.$$("xpath/.//label[contains(., 'New case')]");
await newCase.click();
await waitText("Issue challenge");
const [issue] = await page.$$("xpath/.//button[contains(., 'Issue challenge')]");
await issue.click();
await waitText("Ask the person to read");
await new Promise((r) => setTimeout(r, 1000));
await shot("new-case", await page.$("section.main, [data-testid='stMain']"));
await browser.close();
