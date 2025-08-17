const video = document.getElementById('video');
const canvas = document.getElementById('overlay');
const ctx = canvas.getContext('2d');

const startBtn = document.getElementById('start');
const stopBtn = document.getElementById('stop');
const snapBtn = document.getElementById('snap');
const downloadBtn = document.getElementById('download');

const statusEl = document.getElementById('status');
const fpsEl = document.getElementById('fps');
const latEl = document.getElementById('lat');
const faceEl = document.getElementById('face');
const alertSound = document.getElementById('alertSound');
const alertMsg = document.getElementById('alertMsg');

let ws = null;
let faceModel = null;
let running = false;
let lastFrameTime = performance.now();
let sessionId = null;
let lastLoggedStatus = null;

let headTurnStart = null;
let headTurnActive = false;

async function setupCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: {ideal: 1280}, height: {ideal: 720}, facingMode: 'user' },
    audio: false
  });
  video.srcObject = stream;
  await new Promise(r => video.onloadedmetadata = r);
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
}

async function loadFaceModel() {
  // eslint-disable-next-line no-undef
  faceModel = await blazeface.load();
}

function drawDetections(yolo) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!yolo || !yolo.detections) return;
  for (const det of yolo.detections) {
    const [x, y, w, h] = det.bbox;
    const abs = [x*canvas.width, y*canvas.height, w*canvas.width, h*canvas.height];
    const isDistract = det.class === 'cell phone' || det.class === 'laptop';
    ctx.strokeStyle = isDistract ? '#ef4444' : '#10b981';
    ctx.lineWidth = 2;
    ctx.strokeRect(...abs);
    ctx.fillStyle = '#111827aa';
    ctx.fillRect(abs[0], abs[1] - 18, 140, 18);
    ctx.fillStyle = '#e5e7eb';
    ctx.font = '12px system-ui';
    ctx.fillText(`${det.class} ${(det.conf*100).toFixed(0)}%`, abs[0] + 4, abs[1] - 5);
  }
}

function dataURLFromVideo() {
  const tmp = document.createElement('canvas');
  const tctx = tmp.getContext('2d');
  const W = 640, H = Math.round(640 * (video.videoHeight / video.videoWidth));
  tmp.width = W; tmp.height = H;
  tctx.drawImage(video, 0, 0, W, H);
  return tmp.toDataURL('image/jpeg', 0.75);
}

async function sendFrameLoop() {
  if (!running || !ws || ws.readyState !== WebSocket.OPEN) return;
  const frame = dataURLFromVideo();
  ws.send(JSON.stringify({ frame }));
  setTimeout(sendFrameLoop, 150); // ~6–7 fps to server
}

async function faceLoop() {
  if (!running || !faceModel) return;
  const preds = await faceModel.estimateFaces(video, false);
  faceEl.textContent = `Face: ${preds.length ? 'YES' : 'NO'}`;

  if (preds.length > 0) {
    const face = preds[0];
    const [x, y, w, h] = face.topLeft.concat(face.bottomRight);
    const centerX = (x + w) / 2 / video.videoWidth;

    if (centerX < 0.35 || centerX > 0.65) {
      // Head turned
      if (!headTurnActive) {
        headTurnStart = Date.now();
        headTurnActive = true;
      } else {
        const elapsed = (Date.now() - headTurnStart) / 1000;
        if (elapsed > 3) {
          triggerAlert("Distracted", "Head turned for >3 sec");
          headTurnActive = false; // reset
        }
      }
    } else {
      headTurnActive = false;
      headTurnStart = null;
    }
  } else {
    headTurnActive = false;
    headTurnStart = null;
  }

  setTimeout(faceLoop, 250);
}

function triggerAlert(status, details) {
  alertSound.play();
  alertMsg.style.display = "block";
  setTimeout(() => {
    alertMsg.style.display = "none";
  }, 4000);

  if (sessionId) {
    logEvent(status, details);
  }
}

function updateStatus(yolo, faceYes) {
  const hasPerson = (yolo.detections || []).some(d => d.class === 'person' && d.conf > 0.5);
  const hasPhone  = (yolo.detections || []).some(d => (d.class === 'cell phone' || d.class === 'laptop') && d.conf > 0.5);

  latEl.textContent = `YOLO Latency: ${yolo.perf_ms} ms`;
  const now = performance.now();
  const fps = 1000 / (now - lastFrameTime);
  lastFrameTime = now;
  fpsEl.textContent = `FPS: ${fps.toFixed(1)}`;

  let status, details;
  if (hasPerson && faceYes && !hasPhone) {
    status = 'Focused';
    details = 'Person+Face, no phone';
    statusEl.className = 'status ok';
  } else if (hasPhone) {
    status = 'Distracted';
    details = 'Phone/Laptop detected';
    statusEl.className = 'status bad';
    triggerAlert(status, details);
  } else if (!hasPerson) {
    status = 'Absent';
    details = 'No person detected';
    statusEl.className = 'status bad';
  } else {
    status = 'Possibly distracted';
    details = 'Signals mixed';
    statusEl.className = 'status warn';
  }
  statusEl.textContent = (status === 'Absent' ? '❌ ' : status === 'Distracted' ? '📱 ' : status === 'Focused' ? '✅ ' : '⚠️ ') + status;

  // log only when status changes
  if (sessionId && status !== lastLoggedStatus) {
    lastLoggedStatus = status;
    logEvent(status, details);
  }
}

async function logEvent(status, details) {
  try {
    await fetch(`/log_event?session_id=${encodeURIComponent(sessionId)}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        timestamp: new Date().toISOString(),
        status,
        details
      })
    });
  } catch (e) {
    // ignore
  }
}

startBtn.onclick = async () => {
  if (running) return;
  running = true;
  sessionId = 'sess-' + Date.now();
  lastLoggedStatus = null;

  statusEl.textContent = 'Starting...';
  await setupCamera();
  if (!faceModel) await loadFaceModel();

  const url = `ws://${location.host}/ws`;
  ws = new WebSocket(url);
  ws.onopen = () => {
    statusEl.textContent = 'Live — sending frames';
    sendFrameLoop();
    faceLoop();
    logEvent('Started', 'User started monitoring');
  };
  ws.onmessage = (ev) => {
    const yolo = JSON.parse(ev.data);
    drawDetections(yolo);
    const faceYes = faceEl.textContent.includes('YES');
    updateStatus(yolo, faceYes);
  };
  ws.onclose = () => {
    if (running) statusEl.textContent = 'Connection closed';
    running = false;
  };
};

stopBtn.onclick = () => {
  running = false;
  if (ws) ws.close();
  const stream = video.srcObject;
  if (stream) stream.getTracks().forEach(t => t.stop());
  ctx.clearRect(0,0,canvas.width,canvas.height);
  statusEl.textContent = 'Stopped';
  statusEl.className = 'status';
  if (sessionId) logEvent('Stopped', 'User stopped monitoring');
};
const toneSelect = document.getElementById('alertTone');
const volumeSlider = document.getElementById('alertVolume');

toneSelect.onchange = () => {
  alertSound.src = toneSelect.value;
};
volumeSlider.oninput = () => {
  alertSound.volume = volumeSlider.value;
};

// set defaults
alertSound.src = toneSelect.value;
alertSound.volume = volumeSlider.value;


snapBtn.onclick = () => {
  const a = document.createElement('a');
  a.href = dataURLFromVideo();
  a.download = 'studyfocus_snapshot.jpg';
  a.click();
};

downloadBtn.onclick = () => {
  if (!sessionId) { alert('Start a session first.'); return; }
  window.open(`/download_logs?session_id=${encodeURIComponent(sessionId)}`, '_blank');
};
