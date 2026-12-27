/**
 * Silero VAD v5 running locally in the browser via ONNX Runtime Web.
 *
 * Verified model graph (onnx-community/silero-vad @ e71cae966052b992a7eca6b17738916ce0eca4ec):
 *   Inputs:
 *     - input: float32 [1, 576] (64-sample rolling context + 512-sample 32ms frame at 16kHz)
 *     - state: float32 [2, 1, 128] (persistent LSTM recurrent state across frames)
 *     - sr:    int64   [] (0-D scalar = 16000)
 *   Outputs:
 *     - output: float32 [1, 1] (speech probability in [0, 1])
 *     - stateN: float32 [2, 1, 128] (updated LSTM state)
 *
 * IMPORTANT: Silero VAD detects voice activity; it does NOT remove background noise.
 */

import * as ort from "onnxruntime-web";
import { concatFloat32Arrays } from "./audioCapture";
import { configureOrtWeb } from "./ortConfig";

export interface SileroVadConfig {
  modelUrl: string;
  executionProvider: "wasm" | "webgpu";
  speechThreshold: number; // default 0.5
  negThresholdRatio?: number; // hysteresis exit threshold ratio (default 0.7 of speechThreshold)
  minSpeechDurationMs: number; // ignore short noise bursts (< 250ms)
  silenceDurationMs: number; // end-of-speech pause (default 750ms)
  maxSpeechDurationMs?: number; // safety cap for low-RAM devices (default 20000ms)
  preSpeechPadFrames?: number; // keep ~10 frames (320ms) before speech start so first syllable isn't clipped
}

export interface VadSegmentEvent {
  audio16k: Float32Array;
  durationMs: number;
  avgVadInferenceMs: number;
  peakProbability: number;
}

export interface VadCallbacks {
  onSpeechStart?: () => void;
  onSpeechEnd: (segment: VadSegmentEvent) => void;
  onProbability?: (prob: number, isSpeaking: boolean, inferMs: number) => void;
  onProviderResolved?: (provider: "wasm" | "webgpu", fallbackReason?: string) => void;
}

const SAMPLE_RATE = 16000;
const FRAME_SIZE = 512; // 32 ms at 16 kHz
const CONTEXT_SIZE = 64; // Silero VAD v5 rolling context samples
const FRAME_MS = (FRAME_SIZE / SAMPLE_RATE) * 1000; // 32 ms

export class SileroVadEngine {
  private session: ort.InferenceSession | null = null;
  private activeProvider: "wasm" | "webgpu" = "wasm";
  private state: Float32Array = new Float32Array(2 * 1 * 128);
  private context: Float32Array = new Float32Array(CONTEXT_SIZE);
  private srTensor: ort.Tensor | null = null;

  private config: Required<SileroVadConfig>;
  private callbacks: VadCallbacks;

  // Speech segmentation state machine
  private inSpeech = false;
  private bargeInMode = false;
  private bargeInConfirmFrames: Float32Array[] = [];
  private speechFrames: Float32Array[] = [];
  private preRollFrames: Float32Array[] = [];
  private speechDurationMs = 0;
  private silenceDurationMs = 0;
  private peakProb = 0;
  private ambientRms = 0.005;
  private inferMsSum = 0;
  private inferCount = 0;
  private processingQueue: Promise<void> = Promise.resolve();
  private disposed = false;

  constructor(config: SileroVadConfig, callbacks: VadCallbacks) {
    this.config = {
      modelUrl: config.modelUrl,
      executionProvider: config.executionProvider,
      speechThreshold: config.speechThreshold,
      negThresholdRatio: config.negThresholdRatio ?? 0.7,
      minSpeechDurationMs: config.minSpeechDurationMs,
      silenceDurationMs: config.silenceDurationMs,
      maxSpeechDurationMs: config.maxSpeechDurationMs ?? 20000,
      preSpeechPadFrames: config.preSpeechPadFrames ?? 10,
    };
    this.callbacks = callbacks;
  }

  public get provider(): "wasm" | "webgpu" {
    return this.activeProvider;
  }

  public get isLoaded(): boolean {
    return this.session !== null;
  }

  public get isInSpeech(): boolean {
    return this.inSpeech;
  }

  /**
   * Enable echo-resistant barge-in detection while AI is speaking or generating.
   * Requires sustained high-confidence user speech (~160 ms) before firing onSpeechStart,
   * preserving pre-roll frames so the opening syllables of an interruption are never clipped.
   */
  public setBargeInMode(active: boolean): void {
    if (this.bargeInMode !== active) {
      this.bargeInMode = active;
      this.bargeInConfirmFrames = [];
    }
  }

  public updateConfig(partial: Partial<SileroVadConfig>): void {
    this.config = { ...this.config, ...partial };
  }

  public async init(): Promise<"wasm" | "webgpu"> {
    if (this.session) return this.activeProvider;

    // Load unhashed local /ort/ WASM binaries with single-threaded SIMD (no pthread worker hang)
    configureOrtWeb();

    // Fetch model as ArrayBuffer so ONNX Runtime Web never hits relative-path resolution issues
    const modelResp = await fetch(this.config.modelUrl);
    if (!modelResp.ok) {
      throw new Error(`Failed to fetch Silero VAD model (${modelResp.status} ${modelResp.statusText})`);
    }
    const modelBytes = new Uint8Array(await modelResp.arrayBuffer());

    let fallbackReason: string | undefined;
    const requested = this.config.executionProvider;

    if (requested === "webgpu") {
      const hasWebGpu = typeof navigator !== "undefined" && "gpu" in navigator;
      if (hasWebGpu) {
        try {
          this.session = await ort.InferenceSession.create(modelBytes, {
            executionProviders: ["webgpu"],
            graphOptimizationLevel: "all",
          });
          this.activeProvider = "webgpu";
        } catch (err) {
          fallbackReason = `WebGPU unavailable for Silero VAD (${err instanceof Error ? err.message : String(err)}); fell back to WASM CPU.`;
          this.session = null;
        }
      } else {
        fallbackReason = "Browser WebGPU API is not available; fell back to WASM CPU.";
      }
    }

    if (!this.session) {
      this.session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      this.activeProvider = "wasm";
    }

    // Verified Silero VAD v5 scalar int64 sample rate tensor: shape []
    this.srTensor = new ort.Tensor("int64", BigInt64Array.from([BigInt(SAMPLE_RATE)]), []);
    this.resetState();
    this.disposed = false;
    this.callbacks.onProviderResolved?.(this.activeProvider, fallbackReason);
    return this.activeProvider;
  }

  public resetState(): void {
    this.state = new Float32Array(2 * 1 * 128);
    this.context = new Float32Array(CONTEXT_SIZE);
    this.inSpeech = false;
    this.bargeInConfirmFrames = [];
    this.speechFrames = [];
    this.preRollFrames = [];
    this.speechDurationMs = 0;
    this.silenceDurationMs = 0;
    this.peakProb = 0;
    this.inferMsSum = 0;
    this.inferCount = 0;
  }

  /**
   * Queue a 512-sample 16kHz frame for sequential ONNX VAD inference.
   * Ensures recurrent state is never mutated concurrently.
   */
  public pushFrame(frame512: Float32Array): void {
    if (this.disposed || !this.session) return;
    const copy = new Float32Array(frame512);
    this.processingQueue = this.processingQueue
      .then(() => this.processFrameInternal(copy))
      .catch((err) => {
        console.error("Silero VAD frame inference error:", err);
      });
  }

  private async processFrameInternal(frame512: Float32Array): Promise<void> {
    if (this.disposed || !this.session || !this.srTensor) return;

    // Prepend 64-sample rolling context for Silero VAD v5 -> [1, 576]
    const inputBuf = new Float32Array(CONTEXT_SIZE + FRAME_SIZE);
    inputBuf.set(this.context, 0);
    inputBuf.set(frame512, CONTEXT_SIZE);
    this.context = frame512.slice(FRAME_SIZE - CONTEXT_SIZE);

    const inputTensor = new ort.Tensor("float32", inputBuf, [1, CONTEXT_SIZE + FRAME_SIZE]);
    const stateTensor = new ort.Tensor("float32", this.state, [2, 1, 128]);

    const t0 = performance.now();
    const outputs = await this.session.run({
      input: inputTensor,
      state: stateTensor,
      sr: this.srTensor,
    });
    const inferMs = performance.now() - t0;

    const probTensor = outputs.output;
    const nextStateTensor = outputs.stateN ?? outputs.state;
    const prob = Number((probTensor.data as Float32Array)[0] ?? 0);

    if (nextStateTensor) {
      this.state = new Float32Array(nextStateTensor.data as Float32Array);
    }

    inputTensor.dispose();
    stateTensor.dispose();
    probTensor.dispose();
    nextStateTensor?.dispose();

    const enterThreshold = this.config.speechThreshold;
    const exitThreshold = Math.max(0.1, enterThreshold * this.config.negThresholdRatio);

    let rmsSq = 0;
    for (let i = 0; i < frame512.length; i++) rmsSq += frame512[i] * frame512[i];
    const frameRms = Math.sqrt(rmsSq / frame512.length);

    if (!this.inSpeech) {
      // Track slow-moving ambient room noise floor when Silero is confident there's no foreground speech
      if (prob < exitThreshold) {
        this.ambientRms = this.ambientRms * 0.94 + Math.min(frameRms, 0.03) * 0.06;
      }

      if (this.bargeInMode) {
        // Strict near-field gating while AI is speaking so distant/surrounding voices don't cut off AI
        const bargeThreshold = Math.max(0.75, enterThreshold + 0.2);
        const bargeMinRms = Math.max(0.024, this.ambientRms * 2.5);

        if (prob >= bargeThreshold && frameRms >= bargeMinRms) {
          this.bargeInConfirmFrames.push(frame512);
          // ~7 frames (224 ms) of sustained close-mic user speech confirms genuine interruption
          if (this.bargeInConfirmFrames.length >= 7) {
            this.inSpeech = true;
            this.speechFrames = [...this.preRollFrames, ...this.bargeInConfirmFrames];
            this.preRollFrames = [];
            this.speechDurationMs = this.bargeInConfirmFrames.length * FRAME_MS;
            this.bargeInConfirmFrames = [];
            this.silenceDurationMs = 0;
            this.peakProb = prob;
            this.inferMsSum = inferMs;
            this.inferCount = 1;
            this.callbacks.onSpeechStart?.();
          }
        } else {
          if (this.bargeInConfirmFrames.length > 0) {
            for (const f of this.bargeInConfirmFrames) {
              this.preRollFrames.push(f);
            }
            this.bargeInConfirmFrames = [];
          }
          this.preRollFrames.push(frame512);
          while (this.preRollFrames.length > this.config.preSpeechPadFrames) {
            this.preRollFrames.shift();
          }
        }
      } else {
        this.preRollFrames.push(frame512);
        if (this.preRollFrames.length > this.config.preSpeechPadFrames) {
          this.preRollFrames.shift();
        }

        // Require foreground voice energy above ambient noise floor to ignore faint distant chatter
        const normalMinRms = Math.max(0.01, this.ambientRms * 1.7);
        if (prob >= enterThreshold && frameRms >= normalMinRms) {
          this.inSpeech = true;
          this.speechFrames = [...this.preRollFrames];
          this.preRollFrames = [];
          this.speechDurationMs = FRAME_MS;
          this.silenceDurationMs = 0;
          this.peakProb = prob;
          this.inferMsSum = inferMs;
          this.inferCount = 1;
          this.callbacks.onSpeechStart?.();
        }
      }
    } else {
      this.speechFrames.push(frame512);
      this.inferMsSum += inferMs;
      this.inferCount += 1;
      if (prob > this.peakProb) this.peakProb = prob;

      if (prob >= exitThreshold) {
        this.speechDurationMs += FRAME_MS;
        this.silenceDurationMs = 0;
      } else {
        this.silenceDurationMs += FRAME_MS;
      }

      const totalBufferedMs = this.speechFrames.length * FRAME_MS;
      const reachedSilenceEnd = this.silenceDurationMs >= this.config.silenceDurationMs;
      const reachedMaxCap = totalBufferedMs >= this.config.maxSpeechDurationMs;

      if (reachedSilenceEnd || reachedMaxCap) {
        const validSpeech = this.speechDurationMs >= this.config.minSpeechDurationMs;
        const framesToEmit = this.speechFrames;
        const avgInferMs = this.inferCount > 0 ? this.inferMsSum / this.inferCount : inferMs;
        const peak = this.peakProb;

        // Reset utterance accumulators (keep LSTM state warm for continuous listening)
        this.inSpeech = false;
        this.speechFrames = [];
        this.speechDurationMs = 0;
        this.silenceDurationMs = 0;
        this.peakProb = 0;
        this.inferMsSum = 0;
        this.inferCount = 0;

        if (validSpeech && framesToEmit.length > 0) {
          const audio16k = concatFloat32Arrays(framesToEmit);
          this.callbacks.onSpeechEnd({
            audio16k,
            durationMs: Math.round((audio16k.length / SAMPLE_RATE) * 1000),
            avgVadInferenceMs: Number(avgInferMs.toFixed(2)),
            peakProbability: Number(peak.toFixed(3)),
          });
        }
      }
    }

    this.callbacks.onProbability?.(prob, this.inSpeech, inferMs);
  }

  /** Manually flush any in-progress speech (e.g., when user clicks Stop Listening). */
  public async flush(): Promise<void> {
    await this.processingQueue;
    if (this.inSpeech && this.speechDurationMs >= this.config.minSpeechDurationMs && this.speechFrames.length > 0) {
      const audio16k = concatFloat32Arrays(this.speechFrames);
      const avgInferMs = this.inferCount > 0 ? this.inferMsSum / this.inferCount : 0;
      const peak = this.peakProb;
      this.resetState();
      this.callbacks.onSpeechEnd({
        audio16k,
        durationMs: Math.round((audio16k.length / SAMPLE_RATE) * 1000),
        avgVadInferenceMs: Number(avgInferMs.toFixed(2)),
        peakProbability: Number(peak.toFixed(3)),
      });
    } else {
      this.resetState();
    }
  }

  public async dispose(): Promise<void> {
    this.disposed = true;
    await this.processingQueue.catch(() => {});
    if (this.srTensor) {
      this.srTensor.dispose();
      this.srTensor = null;
    }
    if (this.session) {
      await this.session.release();
      this.session = null;
    }
    this.resetState();
  }
}
