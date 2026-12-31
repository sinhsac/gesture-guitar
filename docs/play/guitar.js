import {
  FilesetResolver,
  HandLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const WASM_ROOT =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

const STORAGE_KEY = "gesture_guitar_layout_v1";

const BASE_FREQS = [82.41, 110.0, 146.83, 196.0, 246.94, 329.63];
const STRING_NAMES = ["E2", "A2", "D3", "G3", "B3", "E4"];
const STRING_THICKNESS = [5, 4, 4, 3, 3, 2];
const STRING_COLORS = [
  "#ffc800", // E2 - amber
  "#34e89e", // A2 - mint green
  "#38bdf8", // D3 - sky blue
  "#f472b6", // G3 - pink
  "#fde047", // B3 - yellow
  "#c084fc", // E4 - violet
];

const MIN_STRING_LEN = 80;
const MAX_STRING_LEN = 600;
const MIN_DRAW_LEN = 40;
const PLUCK_THRESHOLD = 28;
const PLUCK_COOLDOWN = 0.24;
const PANEL_DWELL_TIME = 0.65;
const TIP_IDS = [4, 8, 12, 16, 20];

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

// =========================================================================
// Web Audio Karplus-Strong Plucked Guitar Synthesizer (Continuous Pitch!)
// =========================================================================
class KarplusStrongSynth {
  constructor() {
    this.ctx = null;
    this.masterGain = null;
    this.volume = 0.8;
    this.cache = new Map();
  }

  ensureReady() {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AudioCtx();

      const bodyEq = this.ctx.createBiquadFilter();
      bodyEq.type = "lowshelf";
      bodyEq.frequency.value = 180;
      bodyEq.gain.value = 3.5;

      const warmFilter = this.ctx.createBiquadFilter();
      warmFilter.type = "lowpass";
      warmFilter.frequency.value = 5200;

      const compressor = this.ctx.createDynamicsCompressor();
      compressor.threshold.value = -14;
      compressor.knee.value = 18;
      compressor.ratio.value = 4;

      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this.volume;

      bodyEq.connect(warmFilter);
      warmFilter.connect(compressor);
      compressor.connect(this.masterGain);
      this.masterGain.connect(this.ctx.destination);
      this.inputNode = bodyEq;
    }
    if (this.ctx.state === "suspended") {
      this.ctx.resume();
    }
  }

  setVolume(val) {
    this.volume = Math.max(0, Math.min(1, val));
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.02);
    }
  }

  _getBuffer(freq) {
    const quantized = Math.max(40, Math.min(1400, Math.round(freq)));
    if (this.cache.has(quantized)) {
      return this.cache.get(quantized);
    }

    const sr = this.ctx.sampleRate;
    const duration = quantized < 160 ? 2.2 : 1.7;
    const nSamples = Math.floor(sr * duration);
    const period = Math.max(2, Math.round(sr / quantized));
    const decay = quantized < 180 ? 0.9968 : 0.9955;

    const buf = new Float32Array(period);
    for (let i = 0; i < period; i++) {
      buf[i] = Math.random() * 2 - 1;
    }
    // Slight initial smoothing for warmer acoustic pluck
    for (let i = 1; i < period; i++) {
      buf[i] = 0.5 * (buf[i] + buf[i - 1]);
    }

    const audioBuffer = this.ctx.createBuffer(1, nSamples, sr);
    const out = audioBuffer.getChannelData(0);

    let idx = 0;
    let peak = 0;
    const attackSamples = Math.floor(sr * 0.003);
    for (let i = 0; i < nSamples; i++) {
      const nxt = idx + 1 === period ? 0 : idx + 1;
      const sample = buf[idx];
      buf[idx] = decay * 0.5 * (sample + buf[nxt]);
      idx = nxt;

      const t = i / sr;
      let env = Math.exp(-1.75 * t);
      if (i < attackSamples) env *= i / attackSamples;
      const v = sample * env;
      out[i] = v;
      const av = Math.abs(v);
      if (av > peak) peak = av;
    }

    if (peak > 0) {
      const scale = 0.85 / peak;
      for (let i = 0; i < nSamples; i++) out[i] *= scale;
    }

    if (this.cache.size >= 140) {
      const oldest = this.cache.keys().next().value;
      this.cache.delete(oldest);
    }
    this.cache.set(quantized, audioBuffer);
    return audioBuffer;
  }

  playNote(freq, velocity = 0.75) {
    if (!this.ctx || this.volume <= 0.001) return;
    if (this.ctx.state === "suspended") this.ctx.resume();

    const source = this.ctx.createBufferSource();
    source.buffer = this._getBuffer(freq);

    const gain = this.ctx.createGain();
    gain.gain.value = Math.max(0.15, Math.min(1.0, velocity));

    source.connect(gain);
    gain.connect(this.inputNode);
    source.start();
  }
}

// =========================================================================
// Virtual Guitar String with Fixed Anchors & Standing-Wave Physics
// =========================================================================
class GuitarString {
  constructor(idx, p1, p2, active = true) {
    this.idx = ((idx % BASE_FREQS.length) + BASE_FREQS.length) % BASE_FREQS.length;
    this.p1 = { x: Number(p1.x), y: Number(p1.y) };
    this.p2 = { x: Number(p2.x), y: Number(p2.y) };
    this.active = active;
    this.lastPluckTime = -10;
    this.vibrating = 0;
    this.pluckT = 0.5;
    this.pluckDir = 1;
    this.pluckAmplitude = 0;
  }

  get noteName() {
    return STRING_NAMES[this.idx];
  }

  get color() {
    return STRING_COLORS[this.idx];
  }

  get thickness() {
    return STRING_THICKNESS[this.idx];
  }

  get length() {
    return Math.hypot(this.p2.x - this.p1.x, this.p2.y - this.p1.y);
  }

  get frequency() {
    const len = Math.max(MIN_STRING_LEN, Math.min(MAX_STRING_LEN, this.length));
    const ratio = 1.8 - 1.25 * ((len - MIN_STRING_LEN) / (MAX_STRING_LEN - MIN_STRING_LEN));
    return BASE_FREQS[this.idx] * ratio;
  }

  midPoint() {
    return {
      x: (this.p1.x + this.p2.x) * 0.5,
      y: (this.p1.y + this.p2.y) * 0.5,
    };
  }

  pluckPoint() {
    return {
      x: this.p1.x + this.pluckT * (this.p2.x - this.p1.x),
      y: this.p1.y + this.pluckT * (this.p2.y - this.p1.y),
    };
  }

  projectPoint(pt) {
    const vx = this.p2.x - this.p1.x;
    const vy = this.p2.y - this.p1.y;
    const c2 = vx * vx + vy * vy;
    if (c2 <= 1e-6) {
      return {
        dist: Math.hypot(pt.x - this.p1.x, pt.y - this.p1.y),
        t: 0.5,
        side: 1,
      };
    }
    const wx = pt.x - this.p1.x;
    const wy = pt.y - this.p1.y;
    const t = Math.max(0, Math.min(1, (wx * vx + wy * vy) / c2));
    const cx = this.p1.x + t * vx;
    const cy = this.p1.y + t * vy;
    const dx = pt.x - cx;
    const dy = pt.y - cy;
    const cross = vx * dy - vy * dx;
    return {
      dist: Math.hypot(dx, dy),
      t,
      side: cross >= 0 ? 1 : -1,
    };
  }

  triggerPluck(now, pt = null, strength = 1.0) {
    this.lastPluckTime = now;
    this.vibrating = 1.0;
    if (pt) {
      const proj = this.projectPoint(pt);
      this.pluckT = Math.max(0.08, Math.min(0.92, proj.t));
      this.pluckDir = proj.side;
    } else {
      this.pluckT = 0.5;
      this.pluckDir = 1;
    }
    const gaugeBoost = 1.0 + 0.08 * (BASE_FREQS.length - 1 - this.idx);
    const baseAmp = Math.min(22, Math.max(10, 0.042 * this.length));
    this.pluckAmplitude = baseAmp * gaugeBoost * Math.max(0.55, Math.min(1.25, strength));
  }

  computeWavePoints(now, segments = 36, phaseSign = 1) {
    const pts = new Array(segments + 1);
    const vx = this.p2.x - this.p1.x;
    const vy = this.p2.y - this.p1.y;
    const len = Math.hypot(vx, vy);

    if (this.vibrating <= 0.015 || len <= 1e-4) {
      this.vibrating = 0;
      for (let i = 0; i <= segments; i++) {
        const s = i / segments;
        pts[i] = { x: this.p1.x + s * vx, y: this.p1.y + s * vy };
      }
      return pts;
    }

    const elapsed = Math.max(0, now - this.lastPluckTime);
    const decayRate = 2.25 + 0.35 * this.idx;
    const env = Math.exp(-decayRate * elapsed);
    this.vibrating = env;

    if (env <= 0.015) {
      this.vibrating = 0;
      for (let i = 0; i <= segments; i++) {
        const s = i / segments;
        pts[i] = { x: this.p1.x + s * vx, y: this.p1.y + s * vy };
      }
      return pts;
    }

    // Perpendicular unit normal (works for vertical, horizontal, and diagonal strings)
    const nx = -vy / len;
    const ny = vx / len;
    const omega = 30.0 + 0.14 * this.frequency;
    const cos1 = Math.cos(omega * elapsed);
    const cos2 = Math.cos(2 * omega * elapsed);
    const cos3 = Math.cos(3 * omega * elapsed);
    const harmonic2Coeff = 0.38 * Math.sin(2 * Math.PI * this.pluckT);
    const harmonic3Decay = 0.16 * Math.exp(-1.6 * elapsed);
    const attackDecay = 0.35 * Math.exp(-8.0 * elapsed);

    pts[0] = { x: this.p1.x, y: this.p1.y };
    pts[segments] = { x: this.p2.x, y: this.p2.y };

    for (let i = 1; i < segments; i++) {
      const s = i / segments;
      const mode1 = Math.sin(Math.PI * s) * cos1;
      const mode2 = harmonic2Coeff * Math.sin(2 * Math.PI * s) * cos2;
      const mode3 = harmonic3Decay * Math.sin(3 * Math.PI * s) * cos3;
      const ds = (s - this.pluckT) / 0.22;
      const attackBias = 1.0 + attackDecay * Math.exp(-(ds * ds));
      const disp =
        phaseSign *
        this.pluckDir *
        this.pluckAmplitude *
        env *
        attackBias *
        (mode1 + mode2 + mode3);

      pts[i] = {
        x: this.p1.x + s * vx + disp * nx,
        y: this.p1.y + s * vy + disp * ny,
      };
    }

    return pts;
  }

  toJSON() {
    return {
      idx: this.idx,
      p1: [this.p1.x, this.p1.y],
      p2: [this.p2.x, this.p2.y],
      active: this.active,
    };
  }

  static fromJSON(d) {
    return new GuitarString(
      d.idx ?? 0,
      { x: d.p1[0], y: d.p1[1] },
      { x: d.p2[0], y: d.p2[1] },
      d.active !== false
    );
  }
}

// =========================================================================
// Main Web App: 2-Hand MediaPipe + Spacious Panel + Standing-Wave Canvas
// =========================================================================
function emaPt(prev, curr, alpha = 0.55) {
  if (!prev) return { x: curr.x, y: curr.y };
  return {
    x: prev.x * (1 - alpha) + curr.x * alpha,
    y: prev.y * (1 - alpha) + curr.y * alpha,
  };
}

class GestureGuitarWeb {
  constructor() {
    this.video = document.getElementById("webcam");
    this.canvas = document.getElementById("guitarCanvas");
    this.ctx = this.canvas.getContext("2d");

    this.modePill = document.getElementById("modePill");
    this.fpsPill = document.getElementById("fpsPill");
    this.handsPill = document.getElementById("handsPill");
    this.stringsPill = document.getElementById("stringsPill");
    this.startOverlay = document.getElementById("startOverlay");
    this.startStatus = document.getElementById("startStatus");

    this.synth = new KarplusStrongSynth();
    this.handLandmarker = null;
    this.webcamReady = false;
    this.mouseOnlyMode = false;
    this.mirror = true;
    this.showHelp = true;
    this.running = false;

    this.width = 1280;
    this.height = 720;
    this.panelWidth = 276;
    this.panelButtons = [];

    this.strings = [];
    this.drawStringType = null;
    this.drawingP1 = null;
    this.drawingP2 = null;
    this.drawSource = null; // "two_hand" | "pinch" | "mouse"
    this.drawHandId = null;

    this.mousePos = null;
    this.mouseDown = false;
    this.mouseGrabbed = null; // { stringIdx, point: "p1"|"p2" }

    this.trackedHands = [];
    this.nextHandId = 1;
    this.lastFrameTime = null;
    this.lastVideoTime = -1;
    this.fps = 0;

    this.bannerText = "";
    this.bannerUntil = 0;

    this._bindUI();
    this._resize();
    this.resetStrings();
    this._renderIdlePreview();
  }

  _bindUI() {
    window.addEventListener("resize", () => this._resize());

    document.getElementById("btnStartWebcam").addEventListener("click", () => this.startWebcamMode());
    document.getElementById("btnMouseOnly").addEventListener("click", () => this.startMouseOnlyMode());

    const volSlider = document.getElementById("volumeSlider");
    volSlider.addEventListener("input", () => {
      this.synth.setVolume(Number(volSlider.value) / 100);
    });

    const btnHelp = document.getElementById("btnHelp");
    btnHelp.addEventListener("click", () => {
      this.showHelp = !this.showHelp;
      btnHelp.classList.toggle("active", this.showHelp);
    });

    document.getElementById("btnSave").addEventListener("click", () => this.saveLayout());
    document.getElementById("btnLoad").addEventListener("click", () => this.loadLayout());

    const btnMirror = document.getElementById("btnMirror");
    btnMirror.classList.toggle("active", this.mirror);
    btnMirror.addEventListener("click", () => {
      this.mirror = !this.mirror;
      btnMirror.classList.toggle("active", this.mirror);
    });

    document.getElementById("btnFullscreen").addEventListener("click", () => {
      if (!document.fullscreenElement) {
        document.documentElement.requestFullscreen?.().catch(() => {});
      } else {
        document.exitFullscreen?.().catch(() => {});
      }
    });

    // Pointer (Mouse + Touch) events on canvas
    const getCanvasPt = (e) => {
      const rect = this.canvas.getBoundingClientRect();
      return {
        x: e.clientX - rect.left,
        y: e.clientY - rect.top,
      };
    };

    this.canvas.addEventListener("pointerdown", (e) => {
      this.synth.ensureReady();
      const pt = getCanvasPt(e);
      this.mousePos = pt;
      this.mouseDown = true;
      this._onPointerDown(pt, performance.now() / 1000);
    });

    this.canvas.addEventListener("pointermove", (e) => {
      const pt = getCanvasPt(e);
      this.mousePos = pt;
      this._onPointerMove(pt, performance.now() / 1000);
    });

    window.addEventListener("pointerup", (e) => {
      if (!this.mouseDown) return;
      this.mouseDown = false;
      const pt = getCanvasPt(e);
      this._onPointerUp(pt, performance.now() / 1000);
    });

    // Keyboard shortcuts
    window.addEventListener("keydown", (e) => {
      if (e.target && ["INPUT", "TEXTAREA"].includes(e.target.tagName)) return;
      const now = performance.now() / 1000;
      const k = e.key.toLowerCase();
      if (k >= "1" && k <= "6") {
        this.selectStringType(Number(k) - 1, now);
      } else if (k === "escape") {
        if (this.drawStringType !== null || this.drawingP1 !== null) {
          this.selectStringType(null, now);
        }
      } else if (k === "z" || e.key === "Backspace") {
        this._undoString(now);
      } else if (k === "c") {
        this._clearStrings(now);
      } else if (k === "r") {
        this.resetStrings();
        this._setBanner("Reset về 1 dây mặc định", now, 2.0);
      } else if (k === "s") {
        this.saveLayout();
      } else if (k === "l") {
        this.loadLayout();
      } else if (k === "h") {
        this.showHelp = !this.showHelp;
        btnHelp.classList.toggle("active", this.showHelp);
      }
    });
  }

  _resize() {
    const rect = this.canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const prevW = this.width;
    const prevH = this.height;

    this.width = Math.max(320, Math.floor(rect.width));
    this.height = Math.max(240, Math.floor(rect.height));

    this.canvas.width = Math.floor(this.width * dpr);
    this.canvas.height = Math.floor(this.height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    this.panelButtons = this._buildPanelButtons(this.width, this.height);

    // Keep the initial single unplucked string nicely centered on window resize
    if (
      this.strings.length === 1 &&
      this.strings[0].lastPluckTime < 0 &&
      (prevW !== this.width || prevH !== this.height)
    ) {
      this.strings = this._defaultStrings();
    }
  }

  _effectivePanelWidth() {
    return Math.min(this.panelWidth, Math.max(196, Math.floor(this.width * 0.25)));
  }

  _panelX() {
    return this.width - this._effectivePanelWidth();
  }

  _isInPanel(pt) {
    return Boolean(pt && pt.x >= this._panelX());
  }

  _clampToCanvas(pt) {
    const maxX = Math.max(24, this._panelX() - 12);
    const maxY = Math.max(24, this.height - 12);
    return {
      x: Math.max(12, Math.min(maxX, pt.x)),
      y: Math.max(12, Math.min(maxY, pt.y)),
    };
  }

  _defaultStrings() {
    const playableW = Math.max(220, this._panelX());
    const x = playableW * 0.5;
    const topY = Math.min(115, this.height * 0.16);
    const botY = Math.max(topY + MIN_STRING_LEN, this.height - Math.min(100, this.height * 0.14));
    return [new GuitarString(0, { x, y: topY }, { x, y: botY }, true)];
  }

  _buildPanelButtons(w, h) {
    const pw = this._effectivePanelWidth();
    const px = w - pw;
    const pad = pw >= 240 ? 14 : 10;
    const gapX = pw >= 240 ? 14 : 10;
    const gapY = h >= 580 ? 14 : 10;
    const colW = Math.floor((pw - 2 * pad - gapX) / 2);

    const headerH = h >= 580 ? 74 : 58;
    const footerH = h >= 580 ? 64 : 48;
    const sectionGap = h >= 580 ? 22 : 14;
    const availH = Math.max(240, h - headerH - footerH - sectionGap);

    const gridH = Math.floor(availH * 0.68);
    const cardH = Math.max(48, Math.min(106, Math.floor((gridH - 2 * gapY) / 3)));

    const buttons = [];
    for (let i = 0; i < BASE_FREQS.length; i++) {
      const row = Math.floor(i / 2);
      const col = i % 2;
      const x1 = px + pad + col * (colW + gapX);
      const y1 = headerH + row * (cardH + gapY);
      buttons.push({
        key: `type:${i}`,
        action: "type",
        value: i,
        label: STRING_NAMES[i],
        sublabel: `${Math.round(BASE_FREQS[i])}Hz`,
        rect: { x1, y1, x2: x1 + colW, y2: y1 + cardH },
        color: STRING_COLORS[i],
      });
    }

    const actionsTop = headerH + 3 * cardH + 2 * gapY + sectionGap;
    const remH = Math.max(88, h - footerH - actionsTop);
    const actH = Math.max(36, Math.min(54, Math.floor((remH - gapY) / 2)));

    const xLeft = px + pad;
    const xRight = px + pad + colW + gapX;

    buttons.push({
      key: "undo",
      action: "undo",
      value: null,
      label: "UNDO",
      sublabel: "Xóa dây cuối",
      rect: { x1: xLeft, y1: actionsTop, x2: xLeft + colW, y2: actionsTop + actH },
      color: "#60a5fa",
    });
    buttons.push({
      key: "reset",
      action: "reset",
      value: null,
      label: "RESET",
      sublabel: "1 dây",
      rect: { x1: xRight, y1: actionsTop, x2: xRight + colW, y2: actionsTop + actH },
      color: "#34d399",
    });
    const clearY = actionsTop + actH + gapY;
    buttons.push({
      key: "clear",
      action: "clear",
      value: null,
      label: "CLEAR ALL",
      sublabel: "Xóa hết dây",
      rect: { x1: xLeft, y1: clearY, x2: px + pw - pad, y2: clearY + actH },
      color: "#f87171",
    });

    return buttons;
  }

  _findPanelButton(pt) {
    if (!pt) return null;
    for (const btn of this.panelButtons) {
      const r = btn.rect;
      if (pt.x >= r.x1 && pt.x <= r.x2 && pt.y >= r.y1 && pt.y <= r.y2) {
        return btn;
      }
    }
    return null;
  }

  _setBanner(text, now, duration = 2.6) {
    this.bannerText = text;
    this.bannerUntil = now + duration;
  }

  _releaseAllAnchors() {
    this.mouseGrabbed = null;
    for (const h of this.trackedHands) {
      h.grabbedString = -1;
      h.grabbedPoint = null;
    }
  }

  _cancelDrawing() {
    this.drawingP1 = null;
    this.drawingP2 = null;
    this.drawSource = null;
    this.drawHandId = null;
  }

  resetStrings() {
    this.strings = this._defaultStrings();
    this._releaseAllAnchors();
    this.drawStringType = null;
    this._cancelDrawing();
    this._syncHeaderPills();
  }

  _undoString(now) {
    if (this.strings.length > 0) {
      const removed = this.strings.pop();
      this._releaseAllAnchors();
      this._setBanner(`Đã xóa dây ${removed.noteName}`, now, 1.8);
    } else {
      this._setBanner("Không còn dây để hoàn tác", now, 1.5);
    }
    this._syncHeaderPills();
  }

  _clearStrings(now) {
    this.strings = [];
    this._releaseAllAnchors();
    this._cancelDrawing();
    this._setBanner("Đã xóa toàn bộ dây", now, 2.0);
    this._syncHeaderPills();
  }

  selectStringType(stringType, now = performance.now() / 1000) {
    if (stringType === null || stringType === undefined) {
      this.drawStringType = null;
      this._cancelDrawing();
      this._syncHeaderPills();
      return;
    }

    const idx = ((stringType % BASE_FREQS.length) + BASE_FREQS.length) % BASE_FREQS.length;
    if (this.drawStringType === idx) {
      this.drawStringType = null;
      this._cancelDrawing();
      this._setBanner("Quay về chế độ chơi (PLAY)", now, 1.6);
    } else {
      this.drawStringType = idx;
      this._cancelDrawing();
      this._releaseAllAnchors();
      this._setBanner(
        `Vẽ dây ${STRING_NAMES[idx]}: chụm 2 tay để kéo giãn (hoặc pinch-kéo 1 tay)`,
        now,
        3.2
      );
    }
    this._syncHeaderPills();
  }

  _activatePanelButton(btn, now) {
    if (btn.action === "type") {
      this.selectStringType(btn.value, now);
    } else if (btn.action === "undo") {
      this._undoString(now);
    } else if (btn.action === "reset") {
      this.resetStrings();
      this._setBanner("Reset về 1 dây mặc định", now, 2.0);
    } else if (btn.action === "clear") {
      this._clearStrings(now);
    }
  }

  _commitDrawnString(now) {
    if (this.drawStringType === null || !this.drawingP1 || !this.drawingP2) {
      this._cancelDrawing();
      return null;
    }
    const p1 = this._clampToCanvas(this.drawingP1);
    const p2 = this._clampToCanvas(this.drawingP2);
    const dist = Math.hypot(p2.x - p1.x, p2.y - p1.y);
    const typeIdx = this.drawStringType;
    this._cancelDrawing();

    if (dist < MIN_DRAW_LEN) {
      this._setBanner(`Dây quá ngắn (tối thiểu ${MIN_DRAW_LEN}px)`, now, 1.8);
      return null;
    }

    const s = new GuitarString(typeIdx, p1, p2, true);
    this.strings.push(s);
    this.drawStringType = null;
    for (const h of this.trackedHands) {
      h.lockoutUntil = Math.max(h.lockoutUntil, now + 0.35);
    }
    // Gentle preview pluck when placing a new string
    s.triggerPluck(now, s.midPoint(), 0.7);
    this.synth.playNote(s.frequency, 0.55);
    this._setBanner(`Đã thêm dây ${s.noteName} (${Math.round(s.frequency)}Hz)`, now, 2.2);
    this._syncHeaderPills();
    return s;
  }

  _grabbedAnchorSet() {
    const set = new Set();
    if (this.mouseGrabbed) {
      set.add(`${this.mouseGrabbed.stringIdx}:${this.mouseGrabbed.point}`);
    }
    for (const h of this.trackedHands) {
      if (h.grabbedString >= 0 && h.grabbedPoint) {
        set.add(`${h.grabbedString}:${h.grabbedPoint}`);
      }
    }
    return set;
  }

  _findNearestAnchor(pos, maxDist = 52, excluded = new Set()) {
    let bestDist = maxDist;
    let best = null;
    for (let i = 0; i < this.strings.length; i++) {
      const s = this.strings[i];
      if (!s.active) continue;
      if (!excluded.has(`${i}:p1`)) {
        const d1 = Math.hypot(s.p1.x - pos.x, s.p1.y - pos.y);
        if (d1 < bestDist) {
          bestDist = d1;
          best = { stringIdx: i, point: "p1" };
        }
      }
      if (!excluded.has(`${i}:p2`)) {
        const d2 = Math.hypot(s.p2.x - pos.x, s.p2.y - pos.y);
        if (d2 < bestDist) {
          bestDist = d2;
          best = { stringIdx: i, point: "p2" };
        }
      }
    }
    return best;
  }

  // =========================================================================
  // Save / Load (localStorage)
  // =========================================================================
  saveLayout() {
    const now = performance.now() / 1000;
    try {
      const payload = {
        width: this.width,
        height: this.height,
        strings: this.strings.map((s) => s.toJSON()),
      };
      localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
      this._setBanner(`Đã lưu ${this.strings.length} dây vào trình duyệt`, now, 2.2);
    } catch {
      this._setBanner("Không thể lưu cấu hình vào localStorage", now, 2.2);
    }
  }

  loadLayout() {
    const now = performance.now() / 1000;
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) {
        this._setBanner("Chưa có cấu hình nào được lưu", now, 2.0);
        return;
      }
      const parsed = JSON.parse(raw);
      const list = Array.isArray(parsed) ? parsed : parsed.strings;
      if (!Array.isArray(list)) return;
      this.strings = list.map((d) => GuitarString.fromJSON(d));
      this._releaseAllAnchors();
      this._setBanner(`Đã tải ${this.strings.length} dây đã lưu`, now, 2.2);
      this._syncHeaderPills();
    } catch {
      this._setBanner("Lỗi đọc cấu hình đã lưu", now, 2.2);
    }
  }

  // =========================================================================
  // Pointer (Mouse / Touch) Interaction
  // =========================================================================
  _onPointerDown(pt, now) {
    const btn = this._findPanelButton(pt);
    if (btn) {
      this._activatePanelButton(btn, now);
      return;
    }
    if (this._isInPanel(pt)) return;

    if (this.drawStringType !== null) {
      const clamped = this._clampToCanvas(pt);
      this.drawingP1 = clamped;
      this.drawingP2 = clamped;
      this.drawSource = "mouse";
      return;
    }

    const anchor = this._findNearestAnchor(pt, 28);
    if (anchor) {
      this.mouseGrabbed = anchor;
      return;
    }

    // Direct click near a string plucks it immediately
    this._checkPlucks([pt], now);
  }

  _onPointerMove(pt, now) {
    if (this.drawSource === "mouse" && this.drawingP1) {
      this.drawingP2 = this._clampToCanvas(pt);
      return;
    }

    if (this.mouseGrabbed) {
      const s = this.strings[this.mouseGrabbed.stringIdx];
      if (s) {
        const clamped = this._clampToCanvas(pt);
        if (this.mouseGrabbed.point === "p1") s.p1 = clamped;
        else s.p2 = clamped;
      }
      return;
    }

    // In mouse-only mode (or while holding mouse button), strumming across strings plucks them!
    if ((this.mouseOnlyMode || this.mouseDown) && this.drawStringType === null && !this._isInPanel(pt)) {
      this._checkPlucks([pt], now);
    }
  }

  _onPointerUp(pt, now) {
    if (this.drawSource === "mouse" && this.drawingP1) {
      this.drawingP2 = this._clampToCanvas(pt);
      this._commitDrawnString(now);
    }
    this.mouseGrabbed = null;
  }

  // =========================================================================
  // 2-Hand MediaPipe Tracking, Hover-Dwell Panel, 2-Hand Draw, Tune + Pluck
  // =========================================================================
  _computeVideoCoverTransform() {
    const vw = this.video.videoWidth || 1280;
    const vh = this.video.videoHeight || 720;
    const scale = Math.max(this.width / vw, this.height / vh);
    const drawW = vw * scale;
    const drawH = vh * scale;
    const drawX = (this.width - drawW) * 0.5;
    const drawY = (this.height - drawH) * 0.5;
    return { drawX, drawY, drawW, drawH };
  }

  _landmarksToCanvas(landmarks, transform) {
    const { drawX, drawY, drawW, drawH } = transform;
    return landmarks.map((lm) => {
      const nx = this.mirror ? 1 - lm.x : lm.x;
      return {
        x: drawX + nx * drawW,
        y: drawY + lm.y * drawH,
      };
    });
  }

  _updateTrackedHands(handsCanvasPts, now) {
    const detections = [];
    for (const pts of handsCanvasPts) {
      if (pts.length < 21) continue;
      const wrist = pts[0];
      const midMcp = pts[9];
      const palmCenter = { x: (wrist.x + midMcp.x) * 0.5, y: (wrist.y + midMcp.y) * 0.5 };
      const palmSize = Math.max(45, Math.hypot(midMcp.x - wrist.x, midMcp.y - wrist.y));
      const tips = TIP_IDS.map((i) => pts[i]);
      detections.push({ palmCenter, palmSize, rawThumb: tips[0], rawIndex: tips[1], tips, pts });
    }

    const matched = [];
    const usedPrev = new Set();

    for (const det of detections) {
      let bestPrev = null;
      let bestDist = 240;
      for (const prev of this.trackedHands) {
        if (usedPrev.has(prev.handId)) continue;
        const d = Math.hypot(det.palmCenter.x - prev.palmCenter.x, det.palmCenter.y - prev.palmCenter.y);
        if (d < bestDist) {
          bestDist = d;
          bestPrev = prev;
        }
      }

      let hand;
      if (bestPrev) {
        usedPrev.add(bestPrev.handId);
        hand = bestPrev;
        hand.wasPinching = hand.pinchActive;
        hand.palmCenter = det.palmCenter;
        hand.palmSize = det.palmSize;
        hand.thumbTip = emaPt(hand.thumbTip, det.rawThumb, 0.6);
        hand.indexTip = emaPt(hand.indexTip, det.rawIndex, 0.55);
        hand.fingerTips = det.tips;
        hand.landmarks = det.pts;
      } else {
        hand = {
          handId: this.nextHandId++,
          palmCenter: det.palmCenter,
          palmSize: det.palmSize,
          thumbTip: { ...det.rawThumb },
          indexTip: { ...det.rawIndex },
          fingerTips: det.tips,
          landmarks: det.pts,
          pinchActive: false,
          wasPinching: false,
          pinchPos: null,
          grabbedString: -1,
          grabbedPoint: null,
          hoverBtnKey: null,
          hoverProgress: 0,
          panelCooldownUntil: 0,
          lockoutUntil: 0,
        };
      }

      // Adaptive palm-size pinch threshold with hysteresis
      const enterThresh = Math.max(28, Math.min(68, 0.4 * hand.palmSize));
      const exitThresh = Math.max(40, Math.min(88, 0.56 * hand.palmSize));
      const rawDist = Math.hypot(det.rawThumb.x - det.rawIndex.x, det.rawThumb.y - det.rawIndex.y);
      const thresh = hand.wasPinching ? exitThresh : enterThresh;

      if (rawDist < thresh) {
        const rawMid = {
          x: (det.rawThumb.x + det.rawIndex.x) * 0.5,
          y: (det.rawThumb.y + det.rawIndex.y) * 0.5,
        };
        hand.pinchActive = true;
        hand.pinchPos = emaPt(hand.pinchPos, rawMid, 0.55);
      } else {
        hand.pinchActive = false;
        hand.pinchPos = null;
      }

      matched.push(hand);
    }

    this.trackedHands = matched;
    return matched;
  }

  _processHands(handsCanvasPts, now, dt) {
    const hands = this._updateTrackedHands(handsCanvasPts, now);

    // 1) Right-side Panel Selection (index fingertip hover-dwell 0.65s OR instant pinch-tap)
    for (const hand of hands) {
      if (now < hand.panelCooldownUntil) {
        hand.hoverProgress = 0;
        hand.hoverBtnKey = null;
        continue;
      }

      let btn = this._findPanelButton(hand.indexTip);
      if (!btn && hand.pinchPos) btn = this._findPanelButton(hand.pinchPos);

      if (btn) {
        if (hand.pinchActive && !hand.wasPinching) {
          this._activatePanelButton(btn, now);
          hand.hoverProgress = 0;
          hand.hoverBtnKey = null;
          hand.panelCooldownUntil = now + 0.85;
          hand.lockoutUntil = now + 0.35;
          continue;
        }

        if (hand.hoverBtnKey === btn.key) {
          hand.hoverProgress = Math.min(1, hand.hoverProgress + dt / PANEL_DWELL_TIME);
        } else {
          hand.hoverBtnKey = btn.key;
          hand.hoverProgress = dt / PANEL_DWELL_TIME;
        }

        if (hand.hoverProgress >= 1) {
          this._activatePanelButton(btn, now);
          hand.hoverProgress = 0;
          hand.hoverBtnKey = null;
          hand.panelCooldownUntil = now + 0.9;
        }
      } else {
        hand.hoverProgress = Math.max(0, hand.hoverProgress - 2.5 * dt);
        if (hand.hoverProgress <= 0) hand.hoverBtnKey = null;
      }
    }

    // 2) Draw Mode: 2-hand pinch stretch OR 1-hand pinch-drag
    if (this.drawStringType !== null && this.drawSource !== "mouse") {
      const pinchers = hands.filter(
        (h) => h.pinchActive && h.pinchPos && !this._isInPanel(h.pinchPos) && now >= h.lockoutUntil
      );

      if (pinchers.length >= 2) {
        this.drawingP1 = this._clampToCanvas(pinchers[0].pinchPos);
        this.drawingP2 = this._clampToCanvas(pinchers[1].pinchPos);
        this.drawSource = "two_hand";
        this.drawHandId = null;
      } else if (this.drawSource === "two_hand") {
        this._commitDrawnString(now);
      } else if (pinchers.length === 1) {
        const h = pinchers[0];
        const clamped = this._clampToCanvas(h.pinchPos);
        if (this.drawSource === "pinch" && this.drawHandId === h.handId && this.drawingP1) {
          this.drawingP2 = clamped;
        } else if (this.drawSource === null && !h.wasPinching) {
          this.drawingP1 = clamped;
          this.drawingP2 = clamped;
          this.drawSource = "pinch";
          this.drawHandId = h.handId;
        }
      } else if (this.drawSource === "pinch" && this.drawingP1) {
        this._commitDrawnString(now);
      }
    }

    // 3) Play Mode: independent per-hand anchor dragging (2 hands can grab 2 pegs!)
    if (this.drawStringType === null) {
      for (const hand of hands) {
        if (!hand.pinchActive || !hand.pinchPos || now < hand.lockoutUntil) {
          hand.grabbedString = -1;
          hand.grabbedPoint = null;
          continue;
        }

        if (hand.grabbedString >= 0 && hand.grabbedPoint) {
          const s = this.strings[hand.grabbedString];
          if (s) {
            const clamped = this._clampToCanvas(hand.pinchPos);
            if (hand.grabbedPoint === "p1") s.p1 = clamped;
            else s.p2 = clamped;
          } else {
            hand.grabbedString = -1;
            hand.grabbedPoint = null;
          }
          continue;
        }

        if (this._isInPanel(hand.pinchPos)) continue;

        const excluded = this._grabbedAnchorSet();
        const anchor = this._findNearestAnchor(hand.pinchPos, 54, excluded);
        if (anchor) {
          hand.grabbedString = anchor.stringIdx;
          hand.grabbedPoint = anchor.point;
        }
      }
    }

    // 4) Plucking with any FREE hand (Hand 1 can stretch pitch while Hand 2 plucks!)
    if (this.drawingP1) return;

    const freeTips = [];
    for (const hand of hands) {
      if (hand.grabbedString >= 0) continue;
      if (this._isInPanel(hand.indexTip)) continue;
      freeTips.push(...hand.fingerTips);
    }
    this._checkPlucks(freeTips, now);
  }

  _checkPlucks(tips, now) {
    if (this.drawingP1) return;
    for (const tip of tips) {
      if (this._isInPanel(tip)) continue;
      for (const s of this.strings) {
        if (!s.active) continue;
        const proj = s.projectPoint(tip);
        if (proj.dist < PLUCK_THRESHOLD && now - s.lastPluckTime > PLUCK_COOLDOWN) {
          const vol = 1.0 - (proj.dist / PLUCK_THRESHOLD) * 0.4;
          s.triggerPluck(now, tip, vol);
          this.synth.playNote(s.frequency, vol);
        }
      }
    }
  }

  // =========================================================================
  // Startup: Webcam + MediaPipe OR Mouse-Only Mode
  // =========================================================================
  async startWebcamMode() {
    this.synth.ensureReady();
    this._setStartStatus(`<span class="spinner"></span>Đang yêu cầu quyền Webcam...`);

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          facingMode: "user",
        },
        audio: false,
      });
      this.video.srcObject = stream;
      await this.video.play();
      this.webcamReady = true;
    } catch (err) {
      this._setStartStatus(
        `Không thể mở Webcam (${err.message || err.name}). Bạn có thể dùng chế độ "Thử không cần Webcam".`,
        true
      );
      return;
    }

    this._setStartStatus(`<span class="spinner"></span>Đang tải MediaPipe HandLandmarker (~7.5 MB)...`);
    try {
      const vision = await FilesetResolver.forVisionTasks(WASM_ROOT);
      try {
        this.handLandmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
          runningMode: "VIDEO",
          numHands: 2,
          minHandDetectionConfidence: 0.55,
          minHandPresenceConfidence: 0.55,
          minTrackingConfidence: 0.5,
        });
      } catch {
        // Graceful fallback to CPU delegate if WebGL GPU delegate isn't available
        this.handLandmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate: "CPU" },
          runningMode: "VIDEO",
          numHands: 2,
          minHandDetectionConfidence: 0.55,
          minHandPresenceConfidence: 0.55,
          minTrackingConfidence: 0.5,
        });
      }
    } catch (err) {
      this._setStartStatus(
        `Lỗi tải MediaPipe (${err.message || err}). Bạn vẫn có thể dùng chế độ "Thử không cần Webcam".`,
        true
      );
      return;
    }

    this.mouseOnlyMode = false;
    this.startOverlay.classList.add("hidden");
    this._setBanner("Sẵn sàng! Đưa đầu ngón trỏ sang panel bên phải (0.65s) để chọn & vẽ thêm dây.", performance.now() / 1000, 4.0);
    this._startLoop();
  }

  startMouseOnlyMode() {
    this.synth.ensureReady();
    this.mouseOnlyMode = true;
    this.webcamReady = false;
    this.startOverlay.classList.add("hidden");
    this._setBanner("Chế độ chuột: lướt chuột qua dây để gảy, click panel bên phải để vẽ dây mới!", performance.now() / 1000, 4.0);
    this._startLoop();
  }

  _setStartStatus(html, isError = false) {
    this.startStatus.innerHTML = html;
    this.startStatus.classList.toggle("error", isError);
  }

  _syncHeaderPills() {
    this.stringsPill.textContent = `Strings: ${this.strings.length}`;
    if (this.drawStringType !== null) {
      this.modePill.textContent = `DRAW ${STRING_NAMES[this.drawStringType]}`;
      this.modePill.style.color = STRING_COLORS[this.drawStringType];
      this.modePill.style.borderColor = STRING_COLORS[this.drawStringType];
    } else {
      this.modePill.textContent = this.mouseOnlyMode ? "PLAY (MOUSE)" : "PLAY (2 HANDS)";
      this.modePill.style.color = "#34d399";
      this.modePill.style.borderColor = "rgba(52, 211, 153, 0.45)";
    }
  }

  _startLoop() {
    if (this.running) return;
    this.running = true;
    this._syncHeaderPills();
    const tick = (tsMs) => {
      if (!this.running) return;
      this._frame(tsMs);
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  _renderIdlePreview() {
    const now = performance.now() / 1000;
    this._drawBackground(null);
    this._drawStrings(now);
    this._drawRightPanel([]);
  }

  // =========================================================================
  // Main 60 FPS Render & Detection Loop
  // =========================================================================
  _frame(tsMs) {
    const now = tsMs / 1000;
    const dt = this.lastFrameTime === null ? 0.016 : Math.max(0.001, Math.min(0.2, now - this.lastFrameTime));
    this.lastFrameTime = now;
    this.fps = this.fps === 0 ? 1 / dt : this.fps * 0.9 + (1 / dt) * 0.1;

    let videoTransform = null;
    if (this.webcamReady && this.video.readyState >= 2) {
      videoTransform = this._computeVideoCoverTransform();
      if (this.handLandmarker && this.video.currentTime !== this.lastVideoTime) {
        this.lastVideoTime = this.video.currentTime;
        const result = this.handLandmarker.detectForVideo(this.video, tsMs);
        const handsPts = (result.landmarks || []).map((lms) =>
          this._landmarksToCanvas(lms, videoTransform)
        );
        this._processHands(handsPts, now, dt);
      }
    }

    this._drawBackground(videoTransform);
    this._drawHandSkeletons();
    this._drawStrings(now);
    this._drawNewStringPreview();

    const pointerPts = this.trackedHands.map((h) => h.indexTip);
    if (this.mousePos) pointerPts.push(this.mousePos);
    this._drawRightPanel(pointerPts);
    this._drawHandCursors();
    this._drawHelpOverlay();
    this._drawBanner(now);

    this.fpsPill.textContent = `FPS: ${Math.round(this.fps)}`;
    this.handsPill.textContent = `Hands: ${this.trackedHands.length}`;
  }

  _drawBackground(transform) {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.width, this.height);

    if (transform && this.webcamReady) {
      ctx.save();
      if (this.mirror) {
        ctx.translate(this.width, 0);
        ctx.scale(-1, 1);
      }
      ctx.drawImage(this.video, transform.drawX, transform.drawY, transform.drawW, transform.drawH);
      ctx.restore();
      // Subtle dark vignette so bright neon strings pop crisply
      ctx.fillStyle = "rgba(6, 10, 22, 0.22)";
      ctx.fillRect(0, 0, this.width, this.height);
    } else {
      const grad = ctx.createRadialGradient(
        this._panelX() * 0.5,
        this.height * 0.5,
        40,
        this._panelX() * 0.5,
        this.height * 0.5,
        Math.max(this.width, this.height) * 0.75
      );
      grad.addColorStop(0, "#142042");
      grad.addColorStop(1, "#060913");
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, this.width, this.height);

      // Subtle studio grid lines in mouse-only mode
      ctx.strokeStyle = "rgba(148, 163, 184, 0.06)";
      ctx.lineWidth = 1;
      for (let x = 40; x < this._panelX(); x += 48) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, this.height);
        ctx.stroke();
      }
      for (let y = 40; y < this.height; y += 48) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(this._panelX(), y);
        ctx.stroke();
      }
    }
  }

  _drawHandSkeletons() {
    const ctx = this.ctx;
    for (const hand of this.trackedHands) {
      const pts = hand.landmarks;
      if (!pts || pts.length < 21) continue;

      ctx.strokeStyle = "rgba(226, 232, 240, 0.72)";
      ctx.lineWidth = 2.2;
      ctx.lineCap = "round";
      ctx.beginPath();
      for (const [a, b] of HAND_CONNECTIONS) {
        ctx.moveTo(pts[a].x, pts[a].y);
        ctx.lineTo(pts[b].x, pts[b].y);
      }
      ctx.stroke();

      for (let i = 0; i < pts.length; i++) {
        const isTip = TIP_IDS.includes(i);
        ctx.beginPath();
        ctx.arc(pts[i].x, pts[i].y, isTip ? 5.5 : 3.2, 0, Math.PI * 2);
        ctx.fillStyle = isTip ? "#38bdf8" : "#34d399";
        ctx.fill();
        ctx.strokeStyle = "#0b1020";
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
    }
  }

  _strokePolyline(pts) {
    const ctx = this.ctx;
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) {
      ctx.lineTo(pts[i].x, pts[i].y);
    }
    ctx.stroke();
  }

  _drawStrings(now) {
    const ctx = this.ctx;
    const grabbed = this._grabbedAnchorSet();

    for (let i = 0; i < this.strings.length; i++) {
      const s = this.strings[i];
      if (!s.active) continue;

      ctx.lineCap = "round";
      ctx.lineJoin = "round";

      if (s.vibrating > 0.015) {
        const ptsPos = s.computeWavePoints(now, 36, 1);
        if (s.vibrating > 0.015) {
          const ptsNeg = s.computeWavePoints(now, 36, -1);

          // Translucent motion-blur shimmer (both standing wave phases)
          ctx.save();
          ctx.globalAlpha = 0.28 + 0.25 * s.vibrating;
          ctx.strokeStyle = s.color;
          ctx.lineWidth = s.thickness + 8;
          this._strokePolyline(ptsPos);

          ctx.globalAlpha = 0.34 * s.vibrating;
          ctx.lineWidth = Math.max(1.5, s.thickness);
          this._strokePolyline(ptsNeg);

          // Expanding pluck-point ripple ring
          const elapsed = Math.max(0, now - s.lastPluckTime);
          if (elapsed < 0.36) {
            const rt = elapsed / 0.36;
            const rp = s.pluckPoint();
            ctx.globalAlpha = (1 - rt) * 0.7;
            ctx.lineWidth = 2.2;
            ctx.beginPath();
            ctx.arc(rp.x, rp.y, 10 + 38 * rt, 0, Math.PI * 2);
            ctx.stroke();
          }
          ctx.restore();

          // Crisp vibrating core curve (pinned rigidly at p1 & p2)
          ctx.strokeStyle = "rgba(8, 12, 24, 0.75)";
          ctx.lineWidth = s.thickness + 4;
          this._strokePolyline(ptsPos);

          ctx.strokeStyle = s.color;
          ctx.lineWidth = s.thickness;
          this._strokePolyline(ptsPos);

          if (s.vibrating > 0.22) {
            ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
            ctx.lineWidth = 1.2;
            this._strokePolyline(ptsPos);
          }
        } else {
          this._drawRestString(s);
        }
      } else {
        this._drawRestString(s);
      }

      // FIXED anchor pegs at p1 and p2 (NEVER move on pluck!)
      for (const [key, pt] of [["p1", s.p1], ["p2", s.p2]]) {
        const isGrabbed = grabbed.has(`${i}:${key}`);
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 11, 0, Math.PI * 2);
        ctx.fillStyle = "#0b1020";
        ctx.fill();

        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 8, 0, Math.PI * 2);
        ctx.fillStyle = isGrabbed ? "#22d3ee" : "#e2e8f0";
        ctx.fill();

        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 3.5, 0, Math.PI * 2);
        ctx.fillStyle = s.color;
        ctx.fill();
      }

      // Note & live frequency badge near midpoint
      const mid = s.midPoint();
      const label = `${s.noteName} ${Math.round(s.frequency)}Hz`;
      ctx.font = "600 13px system-ui, -apple-system, sans-serif";
      const tw = ctx.measureText(label).width;
      const bx = mid.x + 14;
      const by = mid.y - 10;
      ctx.fillStyle = "rgba(9, 13, 26, 0.72)";
      ctx.beginPath();
      ctx.roundRect(bx - 6, by - 4, tw + 12, 22, 6);
      ctx.fill();
      ctx.fillStyle = s.color;
      ctx.fillText(label, bx, by + 12);
    }
  }

  _drawRestString(s) {
    const ctx = this.ctx;
    ctx.beginPath();
    ctx.moveTo(s.p1.x, s.p1.y);
    ctx.lineTo(s.p2.x, s.p2.y);
    ctx.strokeStyle = "rgba(8, 12, 24, 0.72)";
    ctx.lineWidth = s.thickness + 4;
    ctx.stroke();

    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.thickness;
    ctx.stroke();

    ctx.strokeStyle = "rgba(255, 255, 255, 0.45)";
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  _drawNewStringPreview() {
    if (this.drawStringType === null || !this.drawingP1 || !this.drawingP2) return;
    const ctx = this.ctx;
    const p1 = this.drawingP1;
    const p2 = this.drawingP2;
    const preview = new GuitarString(this.drawStringType, p1, p2);

    ctx.save();
    ctx.setLineDash([8, 6]);
    ctx.strokeStyle = preview.color;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(p1.x, p1.y);
    ctx.lineTo(p2.x, p2.y);
    ctx.stroke();
    ctx.restore();

    for (const pt of [p1, p2]) {
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 12, 0, Math.PI * 2);
      ctx.strokeStyle = "#22d3ee";
      ctx.lineWidth = 2.5;
      ctx.stroke();
    }

    const mid = { x: (p1.x + p2.x) * 0.5 + 14, y: (p1.y + p2.y) * 0.5 };
    const text =
      preview.length < MIN_DRAW_LEN
        ? `${preview.noteName} (kéo dài thêm...)`
        : `${this.drawSource === "two_hand" ? "2-HAND " : "+ "}${preview.noteName} ${Math.round(preview.frequency)}Hz`;
    ctx.font = "700 14px system-ui, -apple-system, sans-serif";
    const tw = ctx.measureText(text).width;
    ctx.fillStyle = "rgba(9, 13, 26, 0.85)";
    ctx.beginPath();
    ctx.roundRect(mid.x - 6, mid.y - 16, tw + 14, 24, 6);
    ctx.fill();
    ctx.fillStyle = preview.length < MIN_DRAW_LEN ? "#fda4af" : preview.color;
    ctx.fillText(text, mid.x, mid.y);
  }

  _drawRightPanel(pointerPts) {
    const ctx = this.ctx;
    const px = this._panelX();
    const pw = this._effectivePanelWidth();

    // Dark glass sidebar backdrop
    ctx.fillStyle = "rgba(11, 16, 30, 0.84)";
    ctx.fillRect(px, 0, pw, this.height);
    ctx.strokeStyle = "rgba(71, 95, 140, 0.65)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, this.height);
    ctx.stroke();

    // Header
    ctx.fillStyle = "#f1f5f9";
    ctx.font = "700 15px system-ui, -apple-system, sans-serif";
    ctx.fillText("STRING PANEL", px + 14, 28);

    ctx.font = "600 12px system-ui, -apple-system, sans-serif";
    if (this.drawStringType !== null) {
      ctx.fillStyle = STRING_COLORS[this.drawStringType];
      ctx.fillText(`DRAW MODE: ${STRING_NAMES[this.drawStringType]}`, px + 14, 50);
    } else {
      ctx.fillStyle = "#34d399";
      ctx.fillText(this.mouseOnlyMode ? "MODE: PLAY (MOUSE)" : "MODE: PLAY (2 HANDS)", px + 14, 50);
    }

    // Collect max dwell progress per card across both hands
    const dwellMap = new Map();
    for (const h of this.trackedHands) {
      if (h.hoverBtnKey && h.hoverProgress > 0) {
        dwellMap.set(h.hoverBtnKey, Math.max(dwellMap.get(h.hoverBtnKey) || 0, h.hoverProgress));
      }
    }

    for (const btn of this.panelButtons) {
      const r = btn.rect;
      const bw = r.x2 - r.x1;
      const bh = r.y2 - r.y1;
      const isSelected = btn.action === "type" && btn.value === this.drawStringType;
      const dwell = dwellMap.get(btn.key) || 0;
      const isHovered =
        dwell > 0 ||
        pointerPts.some((p) => p && p.x >= r.x1 && p.x <= r.x2 && p.y >= r.y1 && p.y <= r.y2);

      ctx.beginPath();
      ctx.roundRect(r.x1, r.y1, bw, bh, 10);
      ctx.fillStyle = isSelected
        ? "rgba(45, 76, 118, 0.92)"
        : isHovered
          ? "rgba(38, 54, 86, 0.92)"
          : "rgba(22, 30, 49, 0.88)";
      ctx.fill();

      ctx.lineWidth = isSelected ? 2.5 : isHovered ? 2 : 1;
      ctx.strokeStyle = isSelected
        ? btn.color
        : isHovered
          ? "rgba(203, 213, 225, 0.85)"
          : "rgba(60, 76, 108, 0.7)";
      ctx.stroke();

      if (btn.action === "type") {
        // Top colored bar
        ctx.fillStyle = btn.color;
        ctx.beginPath();
        ctx.roundRect(r.x1, r.y1, bw, 6, [10, 10, 0, 0]);
        ctx.fill();

        // Big note label
        ctx.fillStyle = "#f8fafc";
        ctx.font = "700 20px system-ui, -apple-system, sans-serif";
        ctx.fillText(btn.label, r.x1 + 12, r.y1 + 34);

        // Key badge
        ctx.fillStyle = "#94a3b8";
        ctx.font = "600 11px ui-monospace, monospace";
        ctx.fillText(`[${btn.value + 1}]`, r.x2 - 28, r.y1 + 26);

        // Frequency
        ctx.fillStyle = btn.color;
        ctx.font = "600 12px system-ui, -apple-system, sans-serif";
        ctx.fillText(btn.sublabel, r.x1 + 12, r.y1 + 54);

        // String thickness preview bar
        const gy = r.y2 - 15;
        ctx.strokeStyle = btn.color;
        ctx.lineWidth = STRING_THICKNESS[btn.value];
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(r.x1 + 12, gy);
        ctx.lineTo(r.x2 - 12, gy);
        ctx.stroke();
      } else {
        ctx.fillStyle = btn.color;
        ctx.beginPath();
        ctx.roundRect(r.x1, r.y1, 5, bh, [10, 0, 0, 10]);
        ctx.fill();

        ctx.fillStyle = "#f1f5f9";
        ctx.font = "700 13px system-ui, -apple-system, sans-serif";
        ctx.fillText(btn.label, r.x1 + 14, r.y1 + bh * 0.5 + 5);
      }

      // Hover-dwell fill bar along bottom of card
      if (dwell > 0.02) {
        ctx.fillStyle = "#34d399";
        ctx.beginPath();
        ctx.roundRect(r.x1, r.y2 - 6, bw * Math.min(1, dwell), 6, [0, 0, 10, 10]);
        ctx.fill();
      }
    }

    // Footer hints
    const hints =
      this.drawStringType !== null
        ? ["Chụm 2 tay: kéo giãn dây", "Hoặc pinch-kéo 1 tay", "Thả tay ra để chốt dây"]
        : ["Chỉ ngón trỏ 0.65s: chọn ô", "Pinch chốt neo: chỉnh dây", "2 tay: chỉnh + gảy song song"];

    ctx.fillStyle = "#94a3b8";
    ctx.font = "500 11.5px system-ui, -apple-system, sans-serif";
    let fy = this.height - 46;
    for (const line of hints) {
      ctx.fillText(line, px + 14, fy);
      fy += 15;
    }
  }

  _drawHandCursors() {
    const ctx = this.ctx;
    for (const h of this.trackedHands) {
      if (h.pinchActive && h.pinchPos) {
        const col =
          h.grabbedString >= 0 || this.drawStringType !== null ? "#22d3ee" : "#fde047";
        ctx.beginPath();
        ctx.arc(h.pinchPos.x, h.pinchPos.y, 16, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(9, 13, 26, 0.85)";
        ctx.lineWidth = 4;
        ctx.stroke();
        ctx.strokeStyle = col;
        ctx.lineWidth = 2.4;
        ctx.stroke();
      }

      if (this._isInPanel(h.indexTip)) {
        const pt = h.indexTip;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 9, 0, Math.PI * 2);
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 3.5, 0, Math.PI * 2);
        ctx.fillStyle = "#38bdf8";
        ctx.fill();

        if (h.hoverProgress > 0.02) {
          ctx.beginPath();
          ctx.arc(
            pt.x,
            pt.y,
            20,
            -Math.PI / 2,
            -Math.PI / 2 + Math.PI * 2 * Math.min(1, h.hoverProgress)
          );
          ctx.strokeStyle = "#34d399";
          ctx.lineWidth = 3.5;
          ctx.stroke();
        }
      }
    }
  }

  _drawHelpOverlay() {
    if (!this.showHelp) return;
    const ctx = this.ctx;
    const lines = [
      "GESTURE GUITAR (2-HAND WEB)",
      "• Chỉ ngón trỏ 0.65s vào ô bên phải để chọn loại dây",
      "• Vẽ dây: chụm 2 tay kéo giãn hoặc pinch-kéo 1 tay",
      "• Chơi: chạm ngón tay gảy dây (1 tay chỉnh, 1 tay gảy!)",
      "• Phím tắt: 1-6 chọn dây | Z hoàn tác | R reset | H ẩn gợi ý",
    ];
    const boxW = Math.min(430, this._panelX() - 28);
    if (boxW < 220) return;

    ctx.fillStyle = "rgba(9, 13, 26, 0.64)";
    ctx.beginPath();
    ctx.roundRect(14, 14, boxW, 118, 10);
    ctx.fill();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.22)";
    ctx.lineWidth = 1;
    ctx.stroke();

    let y = 34;
    for (let i = 0; i < lines.length; i++) {
      ctx.font =
        i === 0
          ? "700 12.5px system-ui, -apple-system, sans-serif"
          : "500 12px system-ui, -apple-system, sans-serif";
      ctx.fillStyle = i === 0 ? "#38bdf8" : "#e2e8f0";
      ctx.fillText(lines[i], 24, y);
      y += 20;
    }
  }

  _drawBanner(now) {
    if (!this.bannerText || now >= this.bannerUntil) return;
    const ctx = this.ctx;
    ctx.font = "600 14px system-ui, -apple-system, sans-serif";
    const tw = ctx.measureText(this.bannerText).width;
    const x = 18;
    const y = this.height - 24;
    ctx.fillStyle = "rgba(9, 13, 26, 0.82)";
    ctx.beginPath();
    ctx.roundRect(x - 10, y - 20, Math.min(tw + 20, this._panelX() - 24), 30, 8);
    ctx.fill();
    ctx.fillStyle = "#38bdf8";
    ctx.fillText(this.bannerText, x, y);
  }
}

window.addEventListener("DOMContentLoaded", () => {
  new GestureGuitarWeb();
});
