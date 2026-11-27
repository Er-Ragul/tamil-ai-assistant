/**
 * Audio playback & non-blocking browser MMS-TTS ONNX engine.
 *
 * - Runs browser ONNX Runtime Web (naklitechie/mms-tts-ta-ONNX) inside a dedicated Web Worker
 *   (ttsWorker.ts) so the React UI thread NEVER hangs!
 * - Provides a smooth FIFO streaming audio queue (enqueueAudioBuffer / clearQueue) using a
 *   persistent unlocked HTMLAudioElement + Web Audio API fallback so sentence-by-sentence
 *   audio chunks play in real time with zero gaps and instant interruption.
 */

import { encodeWavFromFloat32 } from "./audioCapture";

// Tiny valid 1-sample silent PCM WAV used to unlock HTMLAudioElement inside a user gesture
const SILENT_WAV_DATA_URI =
  "data:audio/wav;base64,UklGRigAAABXQVZFZm10IBIAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA";

export interface TtsSynthesisResult {
  waveform: Float32Array;
  sampleRate: number;
  generationMs: number;
  wavBlobUrl: string;
  normalizedText: string;
}

interface PendingWorkerJob {
  resolve: (data: Record<string, unknown>) => void;
  reject: (err: Error) => void;
}

export class MmsTamilBrowserTts {
  private worker: Worker | null = null;
  private workerLoaded = false;
  private nextJobId = 1;
  private pendingJobs = new Map<number, PendingWorkerJob>();

  private audioCtx: AudioContext | null = null;
  private activeSource: AudioBufferSourceNode | null = null;
  private audioEl: HTMLAudioElement | null = null;
  private activeResolve: (() => void) | null = null;
  private audioUnlocked = false;
  private stopped = false;

  // Streaming FIFO playback queue for real-time sentence-by-sentence audio chunks
  private playQueue: Array<{ url: string; fallbackPcm?: Float32Array; sr?: number }> = [];
  private isPlayingQueue = false;
  private queueIdleResolvers: Array<() => void> = [];

  private readonly baseUrl: string;

  constructor(baseUrl = "/models/sherpa-onnx-vits-rasa-13") {
    this.baseUrl = baseUrl.replace(/\/$/, "");
  }

  public get isLoaded(): boolean {
    return this.workerLoaded;
  }

  public get isPlaying(): boolean {
    return this.isPlayingQueue;
  }

  private getOrCreateWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(new URL("./ttsWorker.ts", import.meta.url), { type: "module" });
      this.worker.onmessage = (evt: MessageEvent<Record<string, unknown>>) => {
        const data = evt.data;
        const id = Number(data.id);
        const job = this.pendingJobs.get(id);
        if (!job) return;
        this.pendingJobs.delete(id);
        if (data.ok) {
          job.resolve(data);
        } else {
          job.reject(new Error(String(data.error || "MMS-TTS Web Worker error")));
        }
      };
      this.worker.onerror = (err) => {
        const error = new Error(`MMS-TTS worker crashed: ${err.message}`);
        this.pendingJobs.forEach((j) => j.reject(error));
        this.pendingJobs.clear();
        this.workerLoaded = false;
      };
    }
    return this.worker;
  }

  private postWorkerJob(payload: Record<string, unknown>): Promise<Record<string, unknown>> {
    const worker = this.getOrCreateWorker();
    const id = this.nextJobId++;
    return new Promise((resolve, reject) => {
      this.pendingJobs.set(id, { resolve, reject });
      worker.postMessage({ ...payload, id });
    });
  }

  /**
   * Call synchronously inside a user click/tap/submit gesture to unlock both
   * HTMLAudioElement and Web Audio API for subsequent async streaming playback.
   */
  public unlockAudio(): void {
    try {
      if (!this.audioEl) {
        const el = new Audio();
        el.preload = "auto";
        (el as HTMLAudioElement & { playsInline?: boolean }).playsInline = true;
        this.audioEl = el;
      }
      if (!this.audioUnlocked && this.audioEl) {
        this.audioEl.muted = true;
        this.audioEl.src = SILENT_WAV_DATA_URI;
        const p = this.audioEl.play();
        if (p) {
          void p
            .then(() => {
              if (this.audioEl) {
                this.audioEl.pause();
                this.audioEl.currentTime = 0;
                this.audioEl.muted = false;
              }
              this.audioUnlocked = true;
            })
            .catch(() => {
              if (this.audioEl) this.audioEl.muted = false;
            });
        }
      }
    } catch {
      // ignore
    }

    try {
      const AudioContextCtor =
        window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!this.audioCtx || this.audioCtx.state === "closed") {
        this.audioCtx = new AudioContextCtor();
      }
      if (this.audioCtx.state === "suspended") {
        void this.audioCtx.resume().catch(() => {});
      }
      const silent = this.audioCtx.createBuffer(1, 1, 22050);
      const src = this.audioCtx.createBufferSource();
      src.buffer = silent;
      src.connect(this.audioCtx.destination);
      src.start(0);
    } catch {
      // ignore
    }
  }

  /** Synthesize Tamil speech off the main UI thread inside ttsWorker.ts (Rasa-13 24 kHz). */
  public async synthesize(
    text: string,
    executionProvider: "wasm" | "webgpu" = "wasm",
    emotionId = 4,
    speakerId = 18
  ): Promise<TtsSynthesisResult> {
    const res = await this.postWorkerJob({
      type: "synthesize",
      baseUrl: this.baseUrl,
      text,
      executionProvider,
      emotionId,
      speakerId,
    });
    this.workerLoaded = true;
    const waveform = res.waveform as Float32Array;
    const sampleRate = Number(res.sampleRate || 24000);
    const generationMs = Number(res.generationMs || 0);
    const normalizedText = String(res.normalizedText || "");
    const wavBlob = encodeWavFromFloat32(waveform, sampleRate);
    const wavBlobUrl = URL.createObjectURL(wavBlob);
    return { waveform, sampleRate, generationMs, wavBlobUrl, normalizedText };
  }

  /** Enqueue a WAV Blob URL for immediate gapless FIFO playback. */
  public enqueueBlobUrl(url: string, fallbackPcm?: Float32Array, sr = 16000): void {
    this.stopped = false;
    this.playQueue.push({ url, fallbackPcm, sr });
    if (!this.isPlayingQueue) {
      void this.drainQueue();
    }
  }

  /** Resolves once all currently queued audio chunks finish playing (or playback is stopped). */
  public waitForQueueIdle(): Promise<void> {
    if (!this.isPlayingQueue && this.playQueue.length === 0) {
      return Promise.resolve();
    }
    return new Promise((resolve) => {
      this.queueIdleResolvers.push(resolve);
    });
  }

  private notifyQueueIdle(): void {
    const resolvers = this.queueIdleResolvers.splice(0);
    resolvers.forEach((r) => r());
  }

  private async drainQueue(): Promise<void> {
    if (this.isPlayingQueue) return;
    this.isPlayingQueue = true;
    try {
      while (!this.stopped && this.playQueue.length > 0) {
        const item = this.playQueue.shift()!;
        await this.playSingleBlobUrl(item.url, item.fallbackPcm, item.sr ?? 16000);
      }
    } finally {
      this.isPlayingQueue = false;
      this.notifyQueueIdle();
    }
  }

  private async playSingleBlobUrl(
    wavBlobUrl: string,
    fallbackWaveform?: Float32Array,
    sampleRate = 16000
  ): Promise<void> {
    if (this.stopped) return;

    // Prefer Web Audio API when AudioContext is running (zero latency & reliable on desktop + mobile),
    // falling back to persistent unlocked HTMLAudioElement when needed.
    if (this.audioEl && this.audioUnlocked) {
      const el = this.audioEl;
      el.muted = false;
      el.volume = 1.0;
      try {
        await new Promise<void>((resolve, reject) => {
          if (this.stopped) {
            resolve();
            return;
          }
          const finish = () => {
            el.onended = null;
            el.onerror = null;
            if (this.activeResolve === finish) this.activeResolve = null;
            resolve();
          };
          this.activeResolve = finish;
          el.onended = finish;
          el.onerror = () => {
            el.onended = null;
            el.onerror = null;
            if (this.activeResolve === finish) this.activeResolve = null;
            reject(new Error("HTMLAudioElement error"));
          };
          el.src = wavBlobUrl;
          el.currentTime = 0;
          const p = el.play();
          if (p) {
            p.catch((err) => {
              el.onended = null;
              el.onerror = null;
              if (this.activeResolve === finish) this.activeResolve = null;
              reject(err);
            });
          }
        });
        return;
      } catch (err) {
        if (this.stopped) return;
        console.warn("HTMLAudioElement play failed, using Web Audio fallback:", err);
      }
    }

    if (this.stopped) return;
    if (fallbackWaveform) {
      await this.playWaveform(fallbackWaveform, sampleRate);
    } else {
      try {
        const resp = await fetch(wavBlobUrl);
        const buf = await resp.arrayBuffer();
        await this.playWavBytes(buf);
      } catch (err) {
        console.warn("Web Audio fallback failed:", err);
      }
    }
  }

  public async playWaveform(waveform: Float32Array, sampleRate = 16000): Promise<void> {
    if (this.stopped) return;
    const AudioContextCtor =
      window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!this.audioCtx || this.audioCtx.state === "closed") {
      this.audioCtx = new AudioContextCtor();
    }
    if (this.audioCtx.state === "suspended") {
      await this.audioCtx.resume().catch(() => {});
    }

    const buffer = this.audioCtx.createBuffer(1, waveform.length, sampleRate);
    buffer.getChannelData(0).set(waveform);

    await new Promise<void>((resolve) => {
      if (!this.audioCtx || this.stopped) {
        resolve();
        return;
      }
      const src = this.audioCtx.createBufferSource();
      src.buffer = buffer;
      src.connect(this.audioCtx.destination);
      const finish = () => {
        if (this.activeSource === src) this.activeSource = null;
        if (this.activeResolve === finish) this.activeResolve = null;
        try {
          src.disconnect();
        } catch {
          // ignore
        }
        resolve();
      };
      this.activeResolve = finish;
      src.onended = finish;
      this.activeSource = src;
      src.start();
    });
  }

  public async playWavBytes(arrayBuffer: ArrayBuffer): Promise<void> {
    if (this.stopped) return;
    const AudioContextCtor =
      window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!this.audioCtx || this.audioCtx.state === "closed") {
      this.audioCtx = new AudioContextCtor();
    }
    if (this.audioCtx.state === "suspended") {
      await this.audioCtx.resume().catch(() => {});
    }

    const decoded = await this.audioCtx.decodeAudioData(arrayBuffer.slice(0));
    await new Promise<void>((resolve) => {
      if (!this.audioCtx || this.stopped) {
        resolve();
        return;
      }
      const src = this.audioCtx.createBufferSource();
      src.buffer = decoded;
      src.connect(this.audioCtx.destination);
      const finish = () => {
        if (this.activeSource === src) this.activeSource = null;
        if (this.activeResolve === finish) this.activeResolve = null;
        try {
          src.disconnect();
        } catch {
          // ignore
        }
        resolve();
      };
      this.activeResolve = finish;
      src.onended = finish;
      this.activeSource = src;
      src.start();
    });
  }

  public stopPlayback(): void {
    this.stopped = true;
    this.playQueue = [];
    if (this.activeSource) {
      try {
        this.activeSource.stop();
        this.activeSource.disconnect();
      } catch {
        // already ended
      }
      this.activeSource = null;
    }
    if (this.audioEl) {
      try {
        this.audioEl.pause();
        this.audioEl.currentTime = 0;
        this.audioEl.onended = null;
        this.audioEl.onerror = null;
      } catch {
        // ignore
      }
    }
    if (this.activeResolve) {
      const r = this.activeResolve;
      this.activeResolve = null;
      r();
    }
    this.notifyQueueIdle();
  }

  public async unload(): Promise<void> {
    this.stopPlayback();
    if (this.worker && this.workerLoaded) {
      try {
        await this.postWorkerJob({ type: "unload" });
      } catch {
        // ignore
      }
      this.workerLoaded = false;
    }
  }
}
