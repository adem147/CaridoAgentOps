import json
import os
import uuid
import urllib.error
import urllib.request

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import HTMLResponse
import uvicorn

app = FastAPI()

# Where the backend services live. Compose sets these to the service names;
# the defaults work when everything runs on the host.
RAG_URL = os.getenv("RAG_URL", "http://localhost:8003").rstrip("/")
AUDIO_URL = os.getenv("AUDIO_URL", "http://localhost:8001").rstrip("/")
VECTOR_URL = os.getenv("VECTOR_URL", "http://localhost:8004").rstrip("/")


def _post_json(url: str, payload: dict, timeout: int = 300) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _multipart_body(field: str, filename: str, content: bytes, content_type: str) -> tuple[bytes, str]:
    boundary = "----CardioAgent-" + uuid.uuid4().hex
    safe_filename = filename.replace("\\", "\\\\").replace('"', '\\"')
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{safe_filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode() + content + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def _probe(url: str, timeout: int = 3) -> dict:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            ok = response.status == 200
            return {"ready": ok, "detail": "ok" if ok else f"HTTP {response.status}"}
    except urllib.error.HTTPError as exc:
        return {"ready": False, "detail": f"HTTP {exc.code}"}
    except urllib.error.URLError as exc:
        return {"ready": False, "detail": str(exc.reason)}
    except TimeoutError:
        return {"ready": False, "detail": "timeout"}


html_content = """
<!DOCTYPE html>
<html lang="en">
    <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>CardioAgent</title>
        <style>
            :root {
                --ink: #14213d;
                --muted: #667085;
                --line: #e7ecf2;
                --border: #d9e1ea;
                --accent: #0c8f82;
                --accent-dark: #087267;
                --accent-soft: #eaf7f5;
                --ok: #16866f;
                --bad: #ba3a3a;
                --warn: #9a6700;
                --radius: 16px;
            }
            * { box-sizing: border-box; }
            html, body { margin: 0; padding: 0; }
            body {
                font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
                background: #f4f7fb;
                color: var(--ink);
                line-height: 1.5;
                min-height: 100vh;
            }
            button, input, textarea { font: inherit; }
            button { cursor: pointer; }

            .topbar {
                height: 72px;
                display: flex;
                align-items: center;
                justify-content: space-between;
                padding: 0 34px;
                background: rgba(255,255,255,.96);
                border-bottom: 1px solid var(--line);
                position: sticky;
                top: 0;
                z-index: 20;
            }
            .brand { display: flex; align-items: center; gap: 12px; }
            .brand-mark {
                width: 38px; height: 38px; border-radius: 11px;
                display: grid; place-items: center;
                color: #fff; background: linear-gradient(145deg, #12a394, #087267);
                box-shadow: 0 7px 18px rgba(12,143,130,.18);
                font-size: 20px; font-weight: 800;
            }
            .brand h1 { margin: 0; font-size: 18px; line-height: 1.1; letter-spacing: -.02em; }
            .brand p { margin: 4px 0 0; color: var(--muted); font-size: 11px; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; }
            .status { display: flex; align-items: center; gap: 8px; }
            .status-item {
                height: 34px; display: flex; align-items: center; gap: 7px;
                padding: 0 10px; border: 1px solid var(--line); border-radius: 999px;
                background: #fff; font-size: 11px;
            }
            .status-dot { width: 7px; height: 7px; border-radius: 50%; background: #aab4c1; box-shadow: 0 0 0 3px #f1f3f6; }
            .status-dot.ok { background: var(--ok); box-shadow: 0 0 0 3px #e5f4ef; }
            .status-dot.bad { background: var(--bad); box-shadow: 0 0 0 3px #faeaea; }
            .status-label { color: var(--muted); font-weight: 700; text-transform: uppercase; letter-spacing: .04em; }

            .wrap { max-width: 1180px; margin: 0 auto; padding: 34px 28px 70px; }
            .page-heading { margin-bottom: 22px; display: flex; align-items: end; justify-content: space-between; }
            .page-heading h2 { margin: 3px 0 0; font-size: 26px; letter-spacing: -.03em; }
            .kicker { margin: 0; color: var(--accent); font-size: 11px; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; }
            .prototype-pill {
                border: 1px solid #dfe8ed; border-radius: 999px; background: #fff;
                padding: 7px 11px; color: var(--muted); font-size: 11px; font-weight: 700;
            }

            .dashboard { display: grid; grid-template-columns: minmax(0, 1.45fr) minmax(300px, .55fr); gap: 18px; align-items: start; }
            .section {
                background: #fff;
                border: 1px solid var(--line);
                border-radius: var(--radius);
                box-shadow: 0 8px 28px rgba(20,33,61,.055);
                padding: 22px;
            }
            .guidelines { grid-column: 1; }
            .audio-card { grid-column: 2; grid-row: 1 / span 2; }
            .section-head { display: flex; align-items: start; justify-content: space-between; gap: 16px; margin-bottom: 16px; }
            .section-head h3 { margin: 2px 0 5px; font-size: 17px; letter-spacing: -.01em; }
            .hint { margin: 0; color: var(--muted); font-size: 13px; }
            .section-icon {
                flex: 0 0 auto; width: 38px; height: 38px; border-radius: 12px;
                display: grid; place-items: center; background: var(--accent-soft);
                color: var(--accent-dark); font-size: 16px; font-weight: 800;
            }

            .input-field {
                width: 100%; border: 1px solid var(--border); border-radius: 12px;
                padding: 13px 14px; font-size: 14px; background: #fbfcfe; color: var(--ink);
                resize: vertical; transition: .16s border, .16s box-shadow, .16s background;
            }
            .input-field::placeholder { color: #98a2b3; }
            .input-field:focus { outline: none; border-color: #75beb6; background: #fff; box-shadow: 0 0 0 4px rgba(12,143,130,.09); }
            .controls { display: flex; gap: 10px; align-items: center; margin-top: 12px; flex-wrap: wrap; }
            .controls label { font-size: 12px; color: var(--muted); font-weight: 700; }
            .segmented { display: flex; padding: 3px; gap: 2px; border: 1px solid var(--line); border-radius: 10px; background: #f6f8fb; }
            .seg-btn {
                border: 0; background: transparent; border-radius: 7px; padding: 6px 9px;
                color: var(--muted); font-weight: 700; font-size: 12px;
            }
            .seg-btn.active { background: #fff; color: var(--accent-dark); box-shadow: 0 1px 5px rgba(20,33,61,.12); }
            .btn {
                border: 1px solid var(--border); border-radius: 10px;
                min-height: 38px; padding: 8px 14px; font-size: 13px; font-weight: 750;
                color: var(--ink); background: #fff; transition: .16s ease;
            }
            .btn:hover { border-color: #b9c5d2; background: #f8fafc; transform: translateY(-1px); }
            .btn:disabled { opacity: .55; cursor: wait; transform: none; }
            .btn.primary { border-color: var(--accent); color: #fff; background: var(--accent); box-shadow: 0 6px 14px rgba(12,143,130,.16); }
            .btn.primary:hover { border-color: var(--accent-dark); background: var(--accent-dark); }

            .examples { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 12px; }
            .examples button {
                border: 1px solid var(--line); border-radius: 999px;
                padding: 6px 10px; font-size: 11px; color: #4d6077; background: #fff;
            }
            .examples button:hover { border-color: #91ccc5; color: var(--accent-dark); background: var(--accent-soft); }
            .error {
                border: 1px solid #f0caca; border-radius: 10px;
                background: #fff6f6; color: var(--bad); font-size: 12px;
                padding: 10px 12px; margin-top: 12px; display: none;
            }
            .error.visible { display: block; }

            .answer { display: none; margin-top: 18px; border-top: 1px solid var(--line); padding-top: 17px; }
            .answer.visible { display: block; }
            .answer-head { display: flex; align-items: center; gap: 8px; margin-bottom: 12px; }
            .status-badge {
                font-size: 10px; font-weight: 800; letter-spacing: .06em; text-transform: uppercase;
                padding: 5px 8px; border: 1px solid; border-radius: 999px;
            }
            .status-ok { color: var(--ok); border-color: #bcded5; background: #edf8f5; }
            .status-warn { color: var(--warn); border-color: #ead49d; background: #fff8e7; }
            .status-bad { color: var(--bad); border-color: #efc0c0; background: #fff2f2; }
            .answer-text {
                margin-bottom: 12px; white-space: pre-wrap;
                font-size: 15px; color: var(--ink); line-height: 1.65;
            }
            .answer-text.refusal { color: #66520d; }
            .cite { color: var(--accent-dark); background: var(--accent-soft); border-radius: 4px; padding: 1px 4px; font-weight: 800; }
            .sources { margin-top: 14px; border-top: 1px solid var(--line); padding-top: 14px; }
            .sources h3 { margin: 0 0 8px; color: var(--muted); font-size: 11px; letter-spacing: .09em; text-transform: uppercase; }
            .source { border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; margin-bottom: 7px; background: #fff; }
            .source.cited { border-color: #9bd0c9; background: #f8fcfb; }
            .source-head { display: flex; justify-content: space-between; gap: 12px; margin-bottom: 5px; }
            .source-rank { color: var(--accent-dark); font-size: 11px; font-weight: 800; }
            .source-meta { color: var(--muted); font-size: 10px; }
            .source-text { color: #3d4c63; font-size: 12px; white-space: pre-wrap; }

            .dropzone {
                min-height: 150px; border: 1.5px dashed #b9c8d5; border-radius: 12px;
                display: flex; flex-direction: column; align-items: center; justify-content: center;
                background: #f9fbfd; text-align: center; cursor: pointer; transition: .16s ease;
            }
            .dropzone:hover { border-color: var(--accent); background: #f5fbfa; }
            .dropzone-icon {
                width: 42px; height: 42px; border-radius: 50%; display: grid; place-items: center;
                margin-bottom: 9px; color: var(--accent-dark); background: var(--accent-soft); font-size: 20px;
            }
            .dropzone #fileName { color: var(--ink); font-size: 13px; font-weight: 750; }
            .dropzone small { color: var(--muted); font-size: 11px; margin-top: 3px; }
            .audio-card .controls { display: grid; grid-template-columns: 1fr; }
            .audio-card .controls input { max-width: none !important; }
            .audio-card .controls .btn { width: 100%; }
            .audio-label {
                display: block; border: 1px solid var(--line); border-radius: 12px;
                padding: 13px 11px; background: #f7f9fc; text-align: center;
                font-weight: 800; font-size: 14px; letter-spacing: .06em; color: var(--ink);
            }
            .audio-label.abnormal { border-color: #efc0c0; color: var(--bad); background: #fff2f2; }
            .audio-label.normal { border-color: #bcded5; color: var(--ok); background: #edf8f5; }
            .metric-table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 12px; }
            .metric-table td { border-bottom: 1px solid var(--line); padding: 9px 2px; vertical-align: top; }
            .metric-table td:first-child { color: var(--muted); width: 44%; }
            .metric-table td:last-child { text-align: right; font-weight: 750; color: var(--ink); overflow-wrap: anywhere; }

            footer {
                grid-column: 1 / -1; margin-top: 2px; color: #8a96a8;
                font-size: 11px; text-align: center;
            }
            footer span { border: 1px solid var(--line); border-radius: 999px; background: #fff; padding: 6px 10px; }

            @media (max-width: 860px) {
                .topbar { padding: 0 18px; }
                .status-item { display: none; }
                .wrap { padding: 24px 16px 50px; }
                .dashboard { grid-template-columns: 1fr; }
                .guidelines, .audio-card { grid-column: 1; grid-row: auto; }
            }
            @media (max-width: 560px) {
                .topbar { height: 64px; }
                .brand p { display: none; }
                .page-heading { align-items: start; }
                .prototype-pill { display: none; }
                .page-heading h2 { font-size: 22px; }
                .section { padding: 16px; }
                .controls .segmented { order: -1; }
            }
        </style>
    </head>
    <body>
        <header class="topbar">
            <div class="brand">
                <div class="brand-mark">CA</div>
                <div>
                    <h1>CardioAgent</h1>
                    <p>Clinical intelligence</p>
                </div>
            </div>
            <nav class="status" aria-label="Service status">
                <div class="status-item"><span class="status-dot" id="dot-llm"></span><span class="status-label">LLM</span> <span id="lbl-llm">—</span></div>
                <div class="status-item"><span class="status-dot" id="dot-vec"></span><span class="status-label">Vector</span> <span id="lbl-vec">—</span></div>
                <div class="status-item"><span class="status-dot" id="dot-audio"></span><span class="status-label">Audio</span> <span id="lbl-audio">—</span></div>
            </nav>
        </header>

        <div class="wrap">
            <div class="page-heading">
                <div>
                    <p class="kicker">Clinical workspace</p>
                    <h2>Decision support</h2>
                </div>
                <span class="prototype-pill">On-premise · Research prototype</span>
            </div>
            <main class="dashboard">
            <section class="section guidelines">
                <div class="section-head">
                    <div>
                        <h3>Guideline Q&amp;A</h3>
                        <p class="hint">Search the indexed ESC corpus and receive cited, evidence-grounded answers.</p>
                    </div>
                    <div class="section-icon" aria-hidden="true">Aa</div>
                </div>
                <form id="askForm">
                    <textarea id="question" class="input-field" rows="5" placeholder="Ask a clinical guideline question…" required aria-label="Clinical question"></textarea>
                    <div class="controls">
                        <label for="k">Excerpts</label>
                        <div class="segmented" role="radiogroup" aria-label="Number of excerpts">
                            <button type="button" class="seg-btn" data-k="2">2</button>
                            <button type="button" class="seg-btn active" data-k="4">4</button>
                            <button type="button" class="seg-btn" data-k="6">6</button>
                            <button type="button" class="seg-btn" data-k="8">8</button>
                        </div>
                        <button type="submit" id="askButton" class="btn primary">Ask</button>
                        <button type="button" id="clearButton" class="btn">Clear</button>
                    </div>
                    <div class="examples" aria-label="Example questions">
                        <button type="button" class="examples__chip" data-q="What are the echocardiographic criteria for severe aortic stenosis?">Criteria for severe AS</button>
                        <button type="button" class="examples__chip" data-q="When is aortic valve replacement indicated in asymptomatic severe aortic stenosis?">Asymptomatic severe AS</button>
                        <button type="button" class="examples__chip" data-q="What antithrombotic therapy is recommended after TAVI?">Antithrombotic after TAVI</button>
                        <button type="button" class="examples__chip" data-q="How often should heart failure treatment be uptitrated?">Uptitration interval</button>
                        <button type="button" class="examples__chip" data-q="How is cardiac amyloidosis diagnosed?">Amyloidosis diagnosis</button>
                    </div>
                </form>

                <div id="askError" class="error"></div>

                <div id="answerBox" class="answer" aria-live="polite">
                    <div class="answer-head">
                        <span id="answerBadge" class="status-badge status-ok">Grounded</span>
                        <span id="answerCosine" class="status-badge status-ok">cosine —</span>
                    </div>
                    <div id="answerText" class="answer-text"></div>
                    <button type="button" id="copyButton" class="btn" style="margin-bottom:10px">Copy answer</button>
                    <div class="sources" id="sources">
                        <h3>Retrieved excerpts</h3>
                        <div id="sourceList"></div>
                    </div>
                </div>
            </section>

            <section class="section audio-card">
                <div class="section-head">
                    <div>
                        <h3>PCG analysis</h3>
                        <p class="hint">Classify a heart-sound recording.</p>
                    </div>
                    <div class="section-icon" aria-hidden="true">♡</div>
                </div>
                <form id="uploadForm">
                    <label for="pcgFile" id="dropZone" class="dropzone">
                        <div class="dropzone-icon" aria-hidden="true">↥</div>
                        <div id="fileName">Click to choose a WAV file</div>
                        <small>Accepts .wav only</small>
                        <input type="file" name="file" id="pcgFile" accept=".wav" required hidden>
                    </label>
                    <div class="controls" style="margin-top:14px">
                        <input type="text" name="prompt" placeholder="Optional recording note…" class="input-field" style="max-width:none">
                        <button type="submit" class="btn primary">Analyse</button>
                    </div>
                </form>

                <div id="audioResult" style="display:none; margin-top:16px;">
                    <span id="audioLabel" class="audio-label normal">—</span>
                    <table class="metric-table">
                        <tbody>
                            <tr><td>Confidence</td><td id="confidencePct">—</td></tr>
                            <tr><td>P(abnormal)</td><td id="confidencePAbnormal">—</td></tr>
                            <tr><td>Model</td><td id="confidenceModel">—</td></tr>
                            <tr><td>File</td><td id="confidenceFile">—</td></tr>
                        </tbody>
                    </table>
                    <div id="audioError" class="error"></div>
                </div>
            </section>

            <footer>
                <span>Research prototype — not a medical device. Verify critical decisions with clinical judgment.</span>
            </footer>
            </main>
        </div>

        <script>
            const askButton = document.getElementById('askButton');
            const questionInput = document.getElementById('question');
            const answerBox = document.getElementById('answerBox');
            const answerBadge = document.getElementById('answerBadge');
            const answerCosine = document.getElementById('answerCosine');
            const answerText = document.getElementById('answerText');
            const sourceList = document.getElementById('sourceList');
            const askError = document.getElementById('askError');
            const askForm = document.getElementById('askForm');
            let currentK = 4;

            async function refreshStatus() {
                try {
                    const r = await fetch('/status');
                    const s = await r.json();
                    setDot('dot-llm', s.llm.ready, 'lbl-llm');
                    setDot('dot-vec', s.vector.ready, 'lbl-vec');
                    setDot('dot-audio', s.audio.ready, 'lbl-audio');
                } catch (e) {
                    ['dot-llm', 'dot-vec', 'dot-audio'].forEach((id, i) => {
                        setDot(id, false, ['lbl-llm','lbl-vec','lbl-audio'][i]);
                    });
                }
            }
            refreshStatus();
            setInterval(refreshStatus, 30000);

            function setDot(id, state, labelId) {
                const el = document.getElementById(id);
                const lbl = labelId ? document.getElementById(labelId) : null;
                el.classList.remove('ok', 'bad');
                if (state === true) {
                    el.classList.add('ok');
                    if (lbl) { lbl.textContent = 'ok'; lbl.style.color = 'var(--ok)'; }
                } else if (state === false) {
                    el.classList.add('bad');
                    if (lbl) { lbl.textContent = 'down'; lbl.style.color = 'var(--bad)'; }
                } else {
                    if (lbl) { lbl.textContent = '—'; lbl.style.color = 'var(--muted)'; }
                }
            }

            document.querySelectorAll('.seg-btn').forEach(btn => {
                btn.addEventListener('click', () => {
                    document.querySelectorAll('.seg-btn').forEach(b => b.classList.remove('active'));
                    btn.classList.add('active');
                    currentK = parseInt(btn.dataset.k, 10);
                });
            });

            document.querySelectorAll('.examples__chip').forEach(chip => {
                chip.addEventListener('click', () => {
                    questionInput.value = chip.dataset.q;
                    questionInput.focus();
                });
            });

            document.getElementById('clearButton').addEventListener('click', () => {
                questionInput.value = '';
                answerBox.className = 'answer';
                askError.className = 'error';
                questionInput.focus();
            });

            document.getElementById('copyButton').addEventListener('click', async () => {
                try {
                    await navigator.clipboard.writeText(answerText.textContent || '');
                    const btn = document.getElementById('copyButton');
                    const original = btn.textContent;
                    btn.textContent = 'Copied';
                    btn.classList.add('primary');
                    setTimeout(() => { btn.textContent = original; btn.classList.remove('primary'); }, 1200);
                } catch (e) { /* clipboard unavailable */ }
            });

            function renderAnswerText(text) {
                while (answerText.firstChild) answerText.removeChild(answerText.firstChild);
                const parts = String(text).split(/(\\[\\d{1,2}\\])/g);
                parts.forEach(part => {
                    if (/^\\[\\d{1,2}\\]$/.test(part)) {
                        const span = document.createElement('span');
                        span.className = 'cite';
                        span.textContent = part;
                        answerText.appendChild(span);
                    } else if (part) answerText.appendChild(document.createTextNode(part));
                });
            }

            async function ask() {
                const question = questionInput.value.trim();
                if (!question) return;

                askError.className = 'error';
                answerBox.className = 'answer';
                askButton.disabled = true;
                askButton.textContent = 'Thinking…';

                try {
                    const response = await fetch('/ask', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ question, k: currentK })
                    });
                    const data = await response.json();
                    if (!response.ok) throw new Error(data.detail || data.error || ('HTTP ' + response.status));

                    answerBadge.className = 'status-badge';
                    const refused = (data.answer || '').startsWith("I don't know");
                    if (refused) {
                        answerBadge.classList.add('status-warn');
                        answerBadge.textContent = 'Not covered by corpus';
                    } else if (data.grounded) {
                        answerBadge.classList.add('status-ok');
                        answerBadge.textContent = 'Grounded';
                    } else {
                        answerBadge.classList.add('status-bad');
                        answerBadge.textContent = 'No valid citation';
                    }

                    const cos = Number(data.best_score || 0).toFixed(3);
                    answerCosine.className = 'status-badge status-ok';
                    answerCosine.textContent = 'cosine ' + cos;

                    renderAnswerText(data.answer);
                    answerText.className = 'answer-text' + (refused ? ' refusal' : '');

                    while (sourceList.firstChild) sourceList.removeChild(sourceList.firstChild);
                    const cited = new Set(data.citations || []);
                    (data.sources || []).forEach(s => {
                        const box = document.createElement('div');
                        box.className = 'source' + (cited.has(s.rank) ? ' cited' : '');
                        if (cited.has(s.rank)) { box.style.borderLeft = '3px solid var(--accent)'; }

                        const head = document.createElement('div');
                        head.className = 'source-head';
                        const rank = document.createElement('span'); rank.className = 'source-rank'; rank.textContent = '[' + s.rank + ']';
                        const meta = document.createElement('span'); meta.className = 'source-meta';
                        meta.textContent = ((s.section || '').slice(0, 60)) + ' · cosine ' + Number(s.score || 0).toFixed(3);
                        head.appendChild(rank); head.appendChild(meta);

                        const body = document.createElement('div'); body.className = 'source-text'; body.textContent = s.text;
                        box.appendChild(head); box.appendChild(body); sourceList.appendChild(box);
                    });

                    answerBox.className = 'answer visible';
                } catch (err) {
                    askError.textContent = 'Error: ' + err.message;
                    askError.className = 'error visible';
                } finally {
                    askButton.disabled = false;
                    askButton.textContent = 'Ask';
                }
            }

            askForm.addEventListener('submit', e => { e.preventDefault(); ask(); });
            questionInput.addEventListener('keydown', e => {
                if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); ask(); }
            });

            // Audio
            const fileInput = document.getElementById('pcgFile');
            const fileName = document.getElementById('fileName');
            const dropZone = document.getElementById('dropZone');
            fileInput.addEventListener('change', () => {
                fileName.textContent = fileInput.files.length ? fileInput.files[0].name : 'Click to choose a WAV file';
            });
            ['dragenter', 'dragover'].forEach(evt => dropZone.addEventListener(evt, e => { e.preventDefault(); dropZone.style.borderColor = 'var(--accent)'; }));
            ['dragleave', 'drop'].forEach(evt => dropZone.addEventListener(evt, e => { e.preventDefault(); dropZone.style.borderColor = 'var(--border)'; }));
            dropZone.addEventListener('drop', e => {
                const files = e.dataTransfer.files;
                if (files.length) { fileInput.files = files; fileName.textContent = files[0].name; }
            });

            const audioResult = document.getElementById('audioResult');
            const audioLabel = document.getElementById('audioLabel');
            const audioError = document.getElementById('audioError');
            const confidencePct = document.getElementById('confidencePct');
            const confidencePAbnormal = document.getElementById('confidencePAbnormal');
            const confidenceModel = document.getElementById('confidenceModel');
            const confidenceFile = document.getElementById('confidenceFile');

            document.getElementById('uploadForm').onsubmit = async (e) => {
                e.preventDefault();
                audioError.className = 'error';
                audioError.textContent = '';
                audioResult.style.display = 'block';
                audioLabel.textContent = 'Analysing…';
                audioLabel.className = 'audio-label';
                confidencePct.textContent = '—';
                confidencePAbnormal.textContent = '—';
                confidenceModel.textContent = '—';
                confidenceFile.textContent = '—';
                try {
                    const response = await fetch('/analyze_pcg', { method: 'POST', body: new FormData(e.target) });
                    const data = await response.json();
                    if (!response.ok) throw new Error(data.detail || data.error || ('HTTP ' + response.status));
                    const label = data.label === 'normal' ? 'normal' : 'abnormal';
                    const confidence = typeof data.confidence === 'number' ? data.confidence : null;
                    const pAbn = typeof data.p_abnormal === 'number' ? data.p_abnormal : null;
                    audioLabel.textContent = label.toUpperCase();
                    audioLabel.className = 'audio-label ' + label;
                    confidencePct.textContent = confidence === null ? 'n/a' : (confidence * 100).toFixed(1) + '%';
                    confidencePAbnormal.textContent = pAbn === null ? 'n/a' : (pAbn * 100).toFixed(1) + '%';
                    confidenceModel.textContent = data.model || '—';
                    confidenceFile.textContent = data.filename || '—';
                } catch (err) {
                    audioError.textContent = 'Error: ' + err.message;
                    audioError.className = 'error visible';
                    audioLabel.textContent = 'FAILED';
                    audioLabel.className = 'audio-label bad';
                }
            };
        </script>
    </body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def read_root():
    return html_content


@app.get("/health")
async def health():
    return {"service": "api-gateway", "status": "ok", "rag_url": RAG_URL}


@app.get("/status")
def status():
    """Short health probe for the UI status bar (short timeouts only)."""
    checks = {
        "llm": _probe(f"{RAG_URL}/health"),
        "vector": _probe(f"{VECTOR_URL}/api/v2/heartbeat"),
        "audio": _probe(f"{AUDIO_URL}/health"),
    }
    ready = all(c["ready"] for c in checks.values())
    return {"overall": "ok" if ready else "degraded", **checks}


@app.post("/ask")
def ask(payload: dict):
    """Proxy a question to the RAG service and return answer + sources.

    Runs as a sync endpoint so FastAPI executes the blocking HTTP calls in its
    threadpool instead of stalling the event loop.
    """
    question = (payload or {}).get("question", "").strip()
    if len(question) < 3:
        raise HTTPException(status_code=400, detail="question is required (at least 3 characters)")

    k = int(payload.get("k", 4) or 4)
    k = max(1, min(k, 10))

    try:
        answer = _post_json(f"{RAG_URL}/answer", {"question": question, "k": k})
        hits = _post_json(f"{RAG_URL}/query", {"question": question, "k": k}).get("hits", [])
    except urllib.error.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"RAG service returned HTTP {exc.code}: {exc.read().decode(errors='replace')[:200]}",
        )
    except urllib.error.URLError as exc:
        raise HTTPException(status_code=503, detail=f"RAG service unreachable at {RAG_URL}: {exc.reason}")
    except TimeoutError:
        raise HTTPException(status_code=504, detail="RAG service timed out")

    return {
        "question": question,
        "answer": answer.get("answer"),
        "grounded": answer.get("grounded"),
        "citations": answer.get("citations") or [],
        "best_score": answer.get("best_score"),
        "sources": [
            {
                "rank": hit["rank"],
                "source": hit["source"],
                "section": hit["section"],
                "score": hit["score"],
                "text": hit["text"][:500],
            }
            for hit in hits
        ],
    }


@app.post("/analyze_pcg")
def analyze_pcg(file: UploadFile = File(...), prompt: str = Form(None)):
    """Forward the WAV to the audio engine and mirror its response.

    Runs as a sync endpoint so FastAPI executes the blocking HTTP call in its
    threadpool instead of stalling the event loop.
    """
    raw = file.file.read()
    content_type = file.content_type or "audio/wav"
    body, content_type_header = _multipart_body("file", file.filename or "upload.wav", raw, content_type)
    request = urllib.request.Request(
        f"{AUDIO_URL}/predict",
        data=body,
        headers={"Content-Type": content_type_header},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Audio engine returned HTTP {exc.code}: {exc.read().decode(errors='replace')[:200]}",
        )
    except urllib.error.URLError as exc:
        raise HTTPException(status_code=503, detail=f"Audio engine unreachable at {AUDIO_URL}: {exc.reason}")
    except TimeoutError:
        raise HTTPException(status_code=504, detail="Audio engine timed out")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Audio analysis failed: {exc}")

    label = result.get("label") or "unknown"
    probability = result.get("probability")
    confidence = max(probability, 1 - probability) if isinstance(probability, (int, float)) else None
    pct = f"{confidence:.1%}" if isinstance(confidence, (int, float)) else "n/a"
    p_abnormal = f"{probability:.1%}" if isinstance(probability, (int, float)) else "n/a"
    message = (
        f"Prediction: {label}\n"
        f"Confidence: {pct}\n"
        f"P(abnormal): {p_abnormal}\n"
        f"Model: {result.get('model')}\n"
        f"File: {file.filename}\n"
        f"Note: {prompt or 'No prompt provided'}"
    )
    return {
        "status": "success",
        "message": message,
        "label": label,
        "prediction": result.get("prediction"),
        "probability": probability,
        "confidence": confidence,
        "p_abnormal": probability,
        "model": result.get("model"),
        "filename": file.filename,
        "note": prompt or "",
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
