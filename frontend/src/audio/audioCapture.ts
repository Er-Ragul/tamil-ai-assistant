/**
 * Web Audio API microphone capture, lightweight preprocessing (optional high-pass filter
 * and RMS noise gate), 16kHz mono downsampling, and PCM WAV encoding.
 *
 * Note: High-pass filtering and a simple noise gate reduce low-frequency rumble and quiet
 * idle hiss, but are NOT full neural noise cancellation.
 */

export interface AudioCaptureOptions {
  targetSampleRate?: number;
  frameSize?: number; // 512 samples at 16kHz = 32ms for Silero VAD
  highPassFilterEnabled?: boolean;
  noiseGateEnabled?: boolean;
  noiseGateThresholdRms?: number;
  onFrame: (frame16k: Float32Array, rms: number) => void;
  onError: (err: Error) => void;
}

export class MicrophoneCapture {
  private stream: MediaStream | null = null;
  private audioCtx: AudioContext | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private hpfNode: BiquadFilterNode | null = null;
  private processorNode: ScriptProcessorNode | null = null;
  private silentGain: GainNode | null = null;

  private residualBuffer: Float32Array = new Float32Array(0);
  private running = false;

  private targetSampleRate: number;
  private frameSize: number;
  private highPassFilterEnabled: boolean;
  private noiseGateEnabled: boolean;
  private noiseGateThresholdRms: number;
  private onFrame: (frame16k: Float32Array, rms: number) => void;
  private onError: (err: Error) => void;

  constructor(options: AudioCaptureOptions) {
    this.targetSampleRate = options.targetSampleRate ?? 16000;
    this.frameSize = options.frameSize ?? 512;
    this.highPassFilterEnabled = options.highPassFilterEnabled ?? true;
    this.noiseGateEnabled = options.noiseGateEnabled ?? true;
    this.noiseGateThresholdRms = options.noiseGateThresholdRms ?? 0.004;
    this.onFrame = options.onFrame;
    this.onError = options.onError;
  }

  public getAudioTrack(): MediaStreamTrack | null {
    return this.stream?.getAudioTracks()[0] ?? null;
  }

  public updatePreprocessing(opts: {
    highPassFilterEnabled?: boolean;
    noiseGateEnabled?: boolean;
    noiseGateThresholdRms?: number;
  }): void {
    if (opts.highPassFilterEnabled !== undefined) {
      this.highPassFilterEnabled = opts.highPassFilterEnabled;
      if (this.hpfNode) {
        this.hpfNode.frequency.value = this.highPassFilterEnabled ? 85 : 1;
      }
    }
    if (opts.noiseGateEnabled !== undefined) {
      this.noiseGateEnabled = opts.noiseGateEnabled;
    }
    if (opts.noiseGateThresholdRms !== undefined) {
      this.noiseGateThresholdRms = opts.noiseGateThresholdRms;
    }
  }

  public async start(): Promise<void> {
    if (this.running) return;

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const isSecure = window.isSecureContext;
      throw new Error(
        isSecure
          ? "Browser microphone API (navigator.mediaDevices.getUserMedia) is not supported."
          : "Microphone access requires a secure context (http://localhost or HTTPS when accessed over LAN)."
      );
    }

    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
        video: false,
      });
    } catch (err) {
      const domErr = err as DOMException;
      if (domErr?.name === "NotAllowedError" || domErr?.name === "PermissionDeniedError") {
        throw new Error(
          "MICROPHONE_PERMISSION_DENIED: Please allow microphone access in your browser address bar and try again."
        );
      }
      if (domErr?.name === "NotFoundError" || domErr?.name === "DevicesNotFoundError") {
        throw new Error(
          "MICROPHONE_NOT_FOUND: No microphone device was detected on this computer."
        );
      }
      throw new Error(`Microphone initialization failed: ${domErr?.message || String(err)}`);
    }

    try {
      const AudioContextCtor = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.audioCtx = new AudioContextCtor();
      if (this.audioCtx.state === "suspended") {
        await this.audioCtx.resume();
      }

      this.sourceNode = this.audioCtx.createMediaStreamSource(this.stream);
      this.hpfNode = this.audioCtx.createBiquadFilter();
      this.hpfNode.type = "highpass";
      this.hpfNode.frequency.value = this.highPassFilterEnabled ? 85 : 1;
      this.hpfNode.Q.value = 0.707;

      // 2048 samples at 48kHz ≈ 42ms; low CPU overhead and works in all browsers without AudioWorklet CORS headaches
      this.processorNode = this.audioCtx.createScriptProcessor(2048, 1, 1);
      this.silentGain = this.audioCtx.createGain();
      this.silentGain.gain.value = 0;

      const inputSampleRate = this.audioCtx.sampleRate;
      this.residualBuffer = new Float32Array(0);
      this.running = true;

      this.processorNode.onaudioprocess = (event: AudioProcessingEvent) => {
        if (!this.running) return;
        const input = event.inputBuffer.getChannelData(0);
        const downsampled = downsampleLinear(input, inputSampleRate, this.targetSampleRate);

        const combined = new Float32Array(this.residualBuffer.length + downsampled.length);
        combined.set(this.residualBuffer, 0);
        combined.set(downsampled, this.residualBuffer.length);

        let offset = 0;
        while (offset + this.frameSize <= combined.length) {
          const frame = combined.slice(offset, offset + this.frameSize);
          offset += this.frameSize;

          const rms = computeRms(frame);
          if (this.noiseGateEnabled && rms < this.noiseGateThresholdRms) {
            // Softly attenuate sub-threshold noise floor
            for (let i = 0; i < frame.length; i++) {
              frame[i] *= 0.15;
            }
          }
          this.onFrame(frame, rms);
        }
        this.residualBuffer = combined.slice(offset);
      };

      this.sourceNode.connect(this.hpfNode);
      this.hpfNode.connect(this.processorNode);
      this.processorNode.connect(this.silentGain);
      this.silentGain.connect(this.audioCtx.destination);
    } catch (err) {
      this.stop();
      const error = err instanceof Error ? err : new Error(String(err));
      this.onError(error);
      throw error;
    }
  }

  public stop(): void {
    this.running = false;
    if (this.processorNode) {
      this.processorNode.onaudioprocess = null;
      this.processorNode.disconnect();
      this.processorNode = null;
    }
    if (this.hpfNode) {
      this.hpfNode.disconnect();
      this.hpfNode = null;
    }
    if (this.sourceNode) {
      this.sourceNode.disconnect();
      this.sourceNode = null;
    }
    if (this.silentGain) {
      this.silentGain.disconnect();
      this.silentGain = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    if (this.audioCtx) {
      void this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }
    this.residualBuffer = new Float32Array(0);
  }
}

export function computeRms(samples: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < samples.length; i++) {
    sum += samples[i] * samples[i];
  }
  return Math.sqrt(sum / Math.max(1, samples.length));
}

export function downsampleLinear(
  input: Float32Array,
  inputSampleRate: number,
  targetSampleRate: number
): Float32Array {
  if (inputSampleRate === targetSampleRate) {
    return new Float32Array(input);
  }
  const ratio = inputSampleRate / targetSampleRate;
  const outputLength = Math.floor(input.length / ratio);
  const output = new Float32Array(outputLength);
  for (let i = 0; i < outputLength; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = input[idx] ?? 0;
    const s1 = input[Math.min(idx + 1, input.length - 1)] ?? s0;
    output[i] = s0 + (s1 - s0) * frac;
  }
  return output;
}

export function concatFloat32Arrays(chunks: Float32Array[]): Float32Array {
  let total = 0;
  for (const c of chunks) total += c.length;
  const out = new Float32Array(total);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out;
}

export function encodeWavFromFloat32(samples: Float32Array, sampleRate = 16000): Blob {
  const numSamples = samples.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeStr(36, "data");
  view.setUint32(40, numSamples * 2, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}
