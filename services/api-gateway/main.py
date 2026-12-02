import os

import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
import uvicorn


app = FastAPI(title="CardioAgent Gateway")
ORCHESTRATOR_URL = os.getenv(
    "ORCHESTRATOR_URL", "http://localhost:8002"
)


HTML = """
<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CardioAgent | Heart-sound review</title>
<style>
:root{--ink:#10233d;--muted:#64748b;--line:#dbe5ee;--canvas:#f4f8fb;--navy:#0b3157;--blue:#1677c8;--aqua:#20b8b1;--soft:#e8f8f6;--shadow:0 18px 46px rgba(24,55,82,.1)}*{box-sizing:border-box}body{margin:0;color:var(--ink);background:var(--canvas);font-family:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}.topbar{height:72px;padding:0 clamp(22px,6vw,90px);display:flex;align-items:center;justify-content:space-between;background:#fff;border-bottom:1px solid var(--line)}.brand{display:flex;align-items:center;gap:12px;font-weight:760;letter-spacing:-.02em}.mark{width:36px;height:36px;display:grid;place-items:center;color:#fff;background:var(--navy);border-radius:11px;font-size:20px}.badge{padding:7px 10px;border-radius:999px;background:var(--soft);color:#087972;font-size:12px;font-weight:700}main{max-width:1160px;margin:auto;padding:clamp(34px,6vw,70px) 22px 64px}.eyebrow{color:var(--blue);font-size:12px;font-weight:800;letter-spacing:.12em;text-transform:uppercase}h1{max-width:760px;margin:12px 0;font-size:clamp(34px,5vw,55px);line-height:1.05;letter-spacing:-.055em}.intro{max-width:650px;color:var(--muted);font-size:17px;line-height:1.65}.workspace{display:grid;grid-template-columns:minmax(0,1.45fr) minmax(285px,.8fr);gap:22px;margin-top:36px}.panel{background:#fff;border:1px solid var(--line);border-radius:20px;box-shadow:var(--shadow)}.form-panel{padding:clamp(22px,4vw,36px)}.heading{display:flex;gap:13px;align-items:flex-start;margin-bottom:28px}.step{width:30px;height:30px;flex:0 0 auto;display:grid;place-items:center;border-radius:50%;background:#e8f1f9;color:var(--navy);font-size:13px;font-weight:800}h2{margin:0;font-size:20px;letter-spacing:-.02em}.helper{margin:5px 0 0;color:var(--muted);font-size:14px;line-height:1.5}.field{margin-top:23px}label{display:block;margin-bottom:9px;font-size:14px;font-weight:750}.optional{color:var(--muted);font-weight:500}.drop{display:flex;align-items:center;gap:14px;min-height:94px;padding:16px;border:1.5px dashed #9eb9cf;border-radius:14px;cursor:pointer;background:#fbfdff;transition:.2s}.drop:hover,.drop.drag{border-color:var(--blue);background:#f2f8fd}.icon{width:42px;height:42px;display:grid;place-items:center;background:#e5f2fb;border-radius:11px;font-size:19px}.drop strong{display:block;font-size:14px}.drop span{color:var(--muted);font-size:13px}input[type=file]{display:none}textarea{width:100%;min-height:116px;resize:vertical;padding:13px 14px;border:1px solid var(--line);border-radius:12px;color:var(--ink);background:#fff;font:inherit;font-size:14px;outline:none}textarea:focus{border-color:var(--blue);box-shadow:0 0 0 3px rgba(22,119,200,.12)}.actions{display:flex;align-items:center;justify-content:space-between;gap:14px;margin-top:26px}.privacy{max-width:300px;color:var(--muted);font-size:12px;line-height:1.45}button{border:0;border-radius:11px;padding:13px 18px;color:#fff;background:var(--navy);cursor:pointer;font:inherit;font-size:14px;font-weight:750;box-shadow:0 8px 16px rgba(11,49,87,.19);transition:.2s}button:hover{background:#104779;transform:translateY(-1px)}button:disabled{cursor:wait;opacity:.66;transform:none}.side{display:grid;gap:20px;align-content:start}.side .panel{padding:24px;box-shadow:none}.status{display:flex;align-items:center;gap:9px;margin:17px 0 9px}.dot{width:9px;height:9px;border-radius:50%;background:var(--aqua);box-shadow:0 0 0 4px var(--soft)}.status strong{font-size:14px}.side p{margin:0;color:var(--muted);font-size:13px;line-height:1.6}.side ul{margin:16px 0 0;padding-left:19px;color:var(--muted);font-size:13px;line-height:1.8}.result{display:none;margin-top:22px;padding:20px;border:1px solid #cce7e4;border-radius:14px;background:#f5fcfb}.result.visible{display:block}.result.error{border-color:#f0c5cd;background:#fff7f8}.result-title{display:flex;justify-content:space-between;gap:10px;margin-bottom:10px;font-weight:800;font-size:14px}.result-title span{color:#087972;font-size:12px}.error .result-title span{color:#ba3c54}.result-body{margin:0;white-space:pre-wrap;color:#315166;font-size:14px;line-height:1.65}footer{margin-top:28px;color:var(--muted);font-size:12px;text-align:center}@media(max-width:760px){.workspace{grid-template-columns:1fr}.actions{align-items:flex-start;flex-direction:column}button{width:100%}.badge{display:none}}
</style></head>
<body><header class="topbar"><div class="brand"><div class="mark">♥</div>CardioAgent</div><div class="badge">Clinical decision support</div></header>
<main><div class="eyebrow">PCG interpretation workspace</div><h1>Review a heart sound with evidence-aware AI support.</h1><p class="intro">Upload a phonocardiogram recording, add the clinical question you want answered, and receive a structured analysis. This tool supports—not replaces—clinical judgement.</p>
<div class="workspace"><section class="panel form-panel"><div class="heading"><div class="step">1</div><div><h2>Submit a recording</h2><p class="helper">Choose a WAV heart-sound recording and provide any question or context.</p></div></div>
<form id="form"><div class="field"><label for="file">PCG audio recording</label><label class="drop" id="drop" for="file"><div class="icon">⌁</div><div><strong id="fileLabel">Choose a WAV file</strong><span id="fileHint">or drag it here · WAV format</span></div></label><input id="file" type="file" name="file" accept=".wav,audio/wav" required></div>
<div class="field"><label for="prompt">Clinical question <span class="optional">(optional)</span></label><textarea id="prompt" name="prompt" placeholder="For example: What guideline-based considerations are relevant if this recording is classified as pathological?"></textarea></div>
<div class="actions"><div class="privacy">Only submit de-identified recordings. Do not include patient-identifying information in your question.</div><button id="submit" type="submit">Analyze recording →</button></div></form>
<div class="result" id="result" aria-live="polite"><div class="result-title">Analysis result <span id="status">Ready</span></div><p class="result-body" id="body"></p></div></section>
<aside class="side"><section class="panel"><h2>Service status</h2><div class="status"><div class="dot"></div><strong>Gateway ready</strong></div><p>Your recording and question will be sent to the CardioAgent analysis workflow.</p></section><section class="panel"><h2>What happens next?</h2><ul><li>The audio model assesses the PCG signal.</li><li>Relevant clinical guidance is retrieved.</li><li>The reasoning model produces a structured explanation with sources.</li></ul></section></aside></div><footer>For research and decision-support use only. Not a diagnostic device.</footer></main>
<script>
const form=document.getElementById('form'),file=document.getElementById('file'),drop=document.getElementById('drop'),label=document.getElementById('fileLabel'),hint=document.getElementById('fileHint'),btn=document.getElementById('submit'),result=document.getElementById('result'),status=document.getElementById('status'),body=document.getElementById('body');
function show(f){if(!f)return;label.textContent=f.name;hint.textContent=(f.size/1024/1024).toFixed(2)+' MB · ready for analysis'}file.onchange=()=>show(file.files[0]);['dragenter','dragover'].forEach(e=>drop.addEventListener(e,x=>{x.preventDefault();drop.classList.add('drag')}));['dragleave','drop'].forEach(e=>drop.addEventListener(e,x=>{x.preventDefault();drop.classList.remove('drag')}));drop.addEventListener('drop',e=>{file.files=e.dataTransfer.files;show(file.files[0])});
form.onsubmit=async e=>{e.preventDefault();if(!file.files[0])return;btn.disabled=true;btn.textContent='Analyzing…';result.className='result visible';status.textContent='In progress';body.textContent='Sending the recording to the analysis workflow…';try{const response=await fetch('/analyze_pcg',{method:'POST',body:new FormData(form)}),data=await response.json();if(!response.ok)throw Error(data.detail||'The analysis request could not be completed.');status.textContent='Complete';body.textContent=data.message||'Analysis completed.'}catch(error){result.className='result visible error';status.textContent='Request failed';body.textContent='Error: '+error.message}finally{btn.disabled=false;btn.textContent='Analyze recording →'}};
</script></body></html>
"""


@app.get("/", response_class=HTMLResponse)
async def read_root():
    return HTML


@app.post("/analyze_pcg")
async def analyze_pcg(file: UploadFile = File(...), prompt: str = Form(None)):
    """Forward the browser upload to the agent-orchestrator service."""
    audio_bytes = await file.read()
    try:
        response = requests.post(
            f"{ORCHESTRATOR_URL}/analyze",
            files={"file": (file.filename, audio_bytes, file.content_type or "audio/wav")},
            data={"question": prompt or ""},
            timeout=180,
        )
        response.raise_for_status()
        result = response.json()
    except requests.RequestException as error:
        raise HTTPException(
            status_code=502,
            detail=f"The analysis service is unavailable: {error}",
        ) from error

    analysis = result.get("analysis")
    if analysis:
        message = (
            f"Audio assessment: {analysis['audio_assessment']}\n\n"
            f"Guideline context: {analysis['guideline_context']}\n\n"
            f"Recommendation: {analysis['recommendation']}\n\n"
            f"Limitations: {analysis['limitations']}"
        )
    else:
        message = (
            f"Audio classification: {result.get('classification', 'unknown')}.\n\n"
            f"Workflow status: {result.get('status', 'unknown')}.\n\n"
            f"{result.get('llm_error') or result.get('rag_error') or ''}"
        ).strip()

    return {
        "status": result.get("status", "completed"),
        "message": message,
        "result": result,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
