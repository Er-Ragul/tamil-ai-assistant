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
  private outputGainNode: GainNode | null = null;
  private outputCompressor: DynamicsCompressorNode | null = null;
  private playbackGain = 1.8;
  private activeSource: AudioBufferSourceNode | null = null;
  private scheduledSources = new Set<AudioBufferSourceNode>();
  private nextScheduleTime = 0;
  private pendingDecodes = 0;
  private playbackGeneration = 0;
  private decodeChain: Promise<void> = Promise.resolve();
  private audioEl: HTMLAudioElement | null = null;
  private nextAudioEl: HTMLAudioElement | null = null;
  private preloadedUrl: string | null = null;
  private activeResolve: (() => void) | null = null;
  private audioUnlocked = false;
  private stopped = false;
  private playbackRate = 1.0;

  // Full-volume Media FIFO playback queue (HTMLAudioElement — matches Replay volume & natural speed)
  private playQueue: Array<{ url: string; revokeAfter?: boolean; fallbackPcm?: Float32Array; sr?: number }> = [];
  private isPlayingQueue = false;
  private queueIdleResolvers: Array<() => void> = [];

  private readonly baseUrl: string;

  constructor(baseUrl = "/models/pocket-tts-tamil-onnx-int4") {
    this.baseUrl = baseUrl.replace(/\/$/, "");
  }

  public get isLoaded(): boolean {
    return this.workerLoaded;
  }

  public get isPlaying(): boolean {
    return this.isPlayingQueue || this.pendingDecodes > 0 || this.scheduledSources.size > 0;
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

  private createMediaElement(): HTMLAudioElement {
    const el = new Audio();
    el.preload = "auto";
    (el as HTMLAudioElement & { playsInline?: boolean }).playsInline = true;
    return el;
  }

  private preloadNextQueued(): void {
    if (this.stopped || this.playQueue.length === 0) return;
    const upcoming = this.playQueue[0];
    if (!upcoming || this.preloadedUrl === upcoming.url) return;
    if (!this.nextAudioEl) {
      this.nextAudioEl = this.createMediaElement();
    }
    this.nextAudioEl.muted = false;
    this.nextAudioEl.volume = 1.0;
    this.nextAudioEl.defaultPlaybackRate = this.playbackRate;
    this.nextAudioEl.playbackRate = this.playbackRate;
    (this.nextAudioEl as HTMLAudioElement & { preservesPitch?: boolean }).preservesPitch = true;
    this.nextAudioEl.src = upcoming.url;
    this.nextAudioEl.load();
    this.preloadedUrl = upcoming.url;
  }

  /**
   * Call synchronously inside a user click/tap/submit gesture to unlock both
   * ping-pong HTMLAudioElements and Web Audio API for gapless async streaming playback.
   */
  public unlockAudio(): void {
    try {
      if (!this.audioEl) {
        this.audioEl = this.createMediaElement();
      }
      if (!this.nextAudioEl) {
        this.nextAudioEl = this.createMediaElement();
      }
      if (!this.audioUnlocked) {
        for (const el of [this.audioEl, this.nextAudioEl]) {
          el.muted = true;
          el.src = SILENT_WAV_DATA_URI;
          const p = el.play();
          if (p) {
            void p
              .then(() => {
                el.pause();
                el.currentTime = 0;
                el.muted = false;
                this.audioUnlocked = true;
              })
              .catch(() => {
                el.muted = false;
              });
          }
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
    speakerId = 8,
    lengthScale = 1.0,
    isContinuation = false
  ): Promise<TtsSynthesisResult> {
    const res = await this.postWorkerJob({
      type: "synthesize",
      baseUrl: this.baseUrl,
      text,
      executionProvider,
      emotionId,
      speakerId,
      lengthScale,
      isContinuation,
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

  private async ensureRunningAudioContext(): Promise<AudioContext | null> {
    try {
      const AudioContextCtor =
        window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AudioContextCtor) return null;
      if (!this.audioCtx || this.audioCtx.state === "closed") {
        this.audioCtx = new AudioContextCtor();
      }
      if (this.audioCtx.state === "suspended") {
        await this.audioCtx.resume().catch(() => {});
      }
      return this.audioCtx.state === "running" ? this.audioCtx : null;
    } catch {
      return null;
    }
  }

  public setPlaybackGain(gain: number): void {
    this.playbackGain = Math.max(0.5, Math.min(3.5, Number(gain) || 1.8));
    if (this.outputGainNode && this.audioCtx) {
      this.outputGainNode.gain.setValueAtTime(this.playbackGain, this.audioCtx.currentTime);
    }
  }

  private getOutputDestination(ctx: AudioContext): AudioNode {
    if (!this.outputGainNode || !this.outputCompressor) {
      const gain = ctx.createGain();
      gain.gain.value = this.playbackGain;
      const comp = ctx.createDynamicsCompressor();
      comp.threshold.value = -1.5;
      comp.knee.value = 6;
      comp.ratio.value = 12;
      comp.attack.value = 0.001;
      comp.release.value = 0.08;
      gain.connect(comp);
      comp.connect(ctx.destination);
      this.outputGainNode = gain;
      this.outputCompressor = comp;
    }
    return this.outputGainNode;
  }

  private scheduleAudioBuffer(ctx: AudioContext, buffer: AudioBuffer): void {
    const now = ctx.currentTime;
    // Small 25ms initial lookahead cushions jitter; subsequent chunks stitch with 0.000ms sample-exact continuity!
    const startAt = this.nextScheduleTime > now + 0.004 ? this.nextScheduleTime : now + 0.025;
    const src = ctx.createBufferSource();
    src.buffer = buffer;
    src.playbackRate.value = this.playbackRate;
    src.connect(this.getOutputDestination(ctx));
    this.scheduledSources.add(src);
    this.nextScheduleTime = startAt + buffer.duration / Math.max(0.5, this.playbackRate);
    src.onended = () => {
      this.scheduledSources.delete(src);
      try {
        src.disconnect();
      } catch {
        // ignore
      }
      this.checkQueueIdle();
    };
    src.start(startAt);
  }

  /**
   * Enqueue a WAV ArrayBuffer for zero-gap Web Audio lookahead playback (strict FIFO order),
   * falling back to HTMLAudioElement if Web Audio is unavailable.
   */
  public enqueueWavBuffer(wavBuffer: ArrayBuffer, fallbackBlobUrl?: string): void {
    this.stopped = false;
    const gen = this.playbackGeneration;
    this.pendingDecodes += 1;
    const copy = wavBuffer.slice(0);

    this.decodeChain = this.decodeChain
      .then(async () => {
        if (this.stopped || gen !== this.playbackGeneration) return;
        const ctx = await this.ensureRunningAudioContext();
        if (this.stopped || gen !== this.playbackGeneration) return;
        if (ctx) {
          const decoded = await ctx.decodeAudioData(copy);
          if (this.stopped || gen !== this.playbackGeneration) return;
          this.scheduleAudioBuffer(ctx, decoded);
          return;
        }
        if (fallbackBlobUrl) {
          this.enqueueBlobUrl(fallbackBlobUrl);
        }
      })
      .catch((err) => {
        console.warn("Gapless Web Audio decode failed, falling back:", err);
        if (!this.stopped && gen === this.playbackGeneration && fallbackBlobUrl) {
          this.enqueueBlobUrl(fallbackBlobUrl);
        }
      })
      .finally(() => {
        this.pendingDecodes = Math.max(0, this.pendingDecodes - 1);
        this.checkQueueIdle();
      });
  }

  /**
   * Enqueue a Float32 PCM waveform directly into Web Audio for zero-gap streaming playback
   * without any WAV encode/decode overhead.
   */
  public enqueueWaveform(waveform: Float32Array, sampleRate = 24000, fallbackBlobUrl?: string): void {
    this.stopped = false;
    const gen = this.playbackGeneration;
    this.pendingDecodes += 1;

    this.decodeChain = this.decodeChain
      .then(async () => {
        if (this.stopped || gen !== this.playbackGeneration) return;
        const ctx = await this.ensureRunningAudioContext();
        if (this.stopped || gen !== this.playbackGeneration) return;
        if (ctx) {
          const buffer = ctx.createBuffer(1, waveform.length, sampleRate);
          buffer.getChannelData(0).set(waveform);
          this.scheduleAudioBuffer(ctx, buffer);
          return;
        }
        const url = fallbackBlobUrl || URL.createObjectURL(encodeWavFromFloat32(waveform, sampleRate));
        this.enqueueBlobUrl(url, waveform, sampleRate);
      })
      .catch((err) => {
        console.warn("Gapless waveform schedule failed, falling back:", err);
        if (!this.stopped && gen === this.playbackGeneration) {
          const url = fallbackBlobUrl || URL.createObjectURL(encodeWavFromFloat32(waveform, sampleRate));
          this.enqueueBlobUrl(url, waveform, sampleRate);
        }
      })
      .finally(() => {
        this.pendingDecodes = Math.max(0, this.pendingDecodes - 1);
        this.checkQueueIdle();
      });
  }

  public setPlaybackRate(rate: number): void {
    this.playbackRate = Math.max(0.65, Math.min(1.5, Number(rate) || 1.0));
    for (const el of [this.audioEl, this.nextAudioEl]) {
      if (el) {
        el.defaultPlaybackRate = this.playbackRate;
        el.playbackRate = this.playbackRate;
      }
    }
  }

  /**
   * Enqueue a 24 kHz Float32 PCM chunk as a WAV Blob on the unlocked HTMLAudioElement Media
   * playback queue — produces the EXACT same full OS Media loudness and crisp speed as Replay!
   */
  public enqueueMediaWaveform(waveform: Float32Array, sampleRate = 24000): void {
    this.stopped = false;
    const wavBlob = encodeWavFromFloat32(waveform, sampleRate);
    const url = URL.createObjectURL(wavBlob);
    this.playQueue.push({ url, revokeAfter: true, fallbackPcm: waveform, sr: sampleRate });
    if (!this.isPlayingQueue) {
      void this.drainQueue();
    } else {
      // Preload next chunk immediately into standby HTMLAudioElement for gapless handoff
      this.preloadNextQueued();
    }
  }

  /** Enqueue a WAV Blob URL for FIFO playback (HTMLAudioElement Media pipeline). */
  public enqueueBlobUrl(url: string, fallbackPcm?: Float32Array, sr = 24000): void {
    this.stopped = false;
    this.playQueue.push({ url, revokeAfter: false, fallbackPcm, sr });
    if (!this.isPlayingQueue) {
      void this.drainQueue();
    } else {
      this.preloadNextQueued();
    }
  }

  /** Resolves once all currently queued audio chunks finish playing (or playback is stopped). */
  public waitForQueueIdle(): Promise<void> {
    if (!this.isPlaying && this.playQueue.length === 0) {
      return Promise.resolve();
    }
    return new Promise((resolve) => {
      this.queueIdleResolvers.push(resolve);
    });
  }

  private checkQueueIdle(): void {
    if (!this.isPlaying && this.playQueue.length === 0) {
      this.nextScheduleTime = 0;
      this.notifyQueueIdle();
    }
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
        try {
          await this.playSingleBlobUrl(item.url, item.fallbackPcm, item.sr ?? 24000);
        } finally {
          if (item.revokeAfter) {
            URL.revokeObjectURL(item.url);
          }
        }
      }
    } finally {
      this.isPlayingQueue = false;
      this.checkQueueIdle();
    }
  }

  private async playSingleBlobUrl(
    wavBlobUrl: string,
    fallbackWaveform?: Float32Array,
    sampleRate = 24000
  ): Promise<void> {
    if (this.stopped) return;

    // Always prefer HTMLAudioElement (identical OS Media pipeline & full loudness as Replay!)
    // Use preloaded standby element when available to eliminate chunk-swap decode pauses.
    let usingPreloaded = false;
    if (this.nextAudioEl && this.preloadedUrl === wavBlobUrl) {
      const prevActive = this.audioEl;
      this.audioEl = this.nextAudioEl;
      this.nextAudioEl = prevActive;
      this.preloadedUrl = null;
      usingPreloaded = true;
    } else if (!this.audioEl) {
      this.audioEl = this.createMediaElement();
    }

    // Immediately preload the following chunk (if already queued) while this chunk plays
    this.preloadNextQueued();

    if (this.audioEl) {
      const el = this.audioEl;
      el.muted = false;
      el.volume = 1.0;
      el.defaultPlaybackRate = this.playbackRate;
      el.playbackRate = this.playbackRate;
      (el as HTMLAudioElement & { preservesPitch?: boolean }).preservesPitch = true;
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
          if (!usingPreloaded) {
            el.src = wavBlobUrl;
          }
          el.currentTime = 0;
          el.defaultPlaybackRate = this.playbackRate;
          el.playbackRate = this.playbackRate;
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
        this.audioUnlocked = true;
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
    this.playbackGeneration += 1;
    this.nextScheduleTime = 0;
    const dropped = this.playQueue.splice(0);
    for (const item of dropped) {
      if (item.revokeAfter) URL.revokeObjectURL(item.url);
    }
    for (const src of this.scheduledSources) {
      try {
        src.onended = null;
        src.stop();
        src.disconnect();
      } catch {
        // already ended
      }
    }
    this.scheduledSources.clear();
    if (this.activeSource) {
      try {
        this.activeSource.stop();
        this.activeSource.disconnect();
      } catch {
        // already ended
      }
      this.activeSource = null;
    }
    this.preloadedUrl = null;
    for (const el of [this.audioEl, this.nextAudioEl]) {
      if (el) {
        try {
          el.pause();
          el.currentTime = 0;
          el.onended = null;
          el.onerror = null;
        } catch {
          // ignore
        }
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
