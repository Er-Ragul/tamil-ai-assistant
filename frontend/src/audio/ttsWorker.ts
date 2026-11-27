/**
 * Dedicated Web Worker for running MatiasLin/sherpa-onnx-vits-rasa-13 via ONNX Runtime Web
 * off the main browser UI thread (24 kHz native Tamil female voice, sid=18).
 */

import * as ort from "onnxruntime-web";
import { normalizeTamilForMmsTts, splitIntoTtsChunks } from "./tamilNormalizer";

ort.env.wasm.wasmPaths = "/ort/";
ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;
ort.env.wasm.proxy = false;

let session: ort.InferenceSession | null = null;
let tokensMap: Record<string, number> = {};
const SAMPLE_RATE = 24000;

interface WorkerRequest {
  id: number;
  type: "init" | "synthesize" | "unload";
  baseUrl?: string;
  text?: string;
  speakerId?: number;
  emotionId?: number;
  executionProvider?: "wasm" | "webgpu";
}

async function ensureLoaded(baseUrl: string, executionProvider: "wasm" | "webgpu"): Promise<void> {
  if (session) return;
  const cleanBase = baseUrl.replace(/\/$/, "");
  const tokRes = await fetch(`${cleanBase}/tokens.txt`);
  if (!tokRes.ok) {
    throw new Error("Rasa-13 Tamil ONNX tokens.txt unavailable on local server.");
  }

  const tokText = await tokRes.text();
  const parsed: Record<string, number> = {};
  for (const line of tokText.split(/\r?\n/)) {
    if (!line) continue;
    const idx = line.lastIndexOf(" ");
    if (idx <= 0) continue;
    parsed[line.slice(0, idx)] = Number(line.slice(idx + 1));
  }
  tokensMap = parsed;

  const modelResp = await fetch(`${cleanBase}/model.onnx`);
  if (!modelResp.ok) {
    throw new Error(`Failed to fetch Rasa-13 TTS model (${modelResp.status})`);
  }
  const modelBytes = new Uint8Array(await modelResp.arrayBuffer());

  if (executionProvider === "webgpu" && "gpu" in navigator) {
    try {
      session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ["webgpu"],
        graphOptimizationLevel: "all",
      });
    } catch {
      session = null;
    }
  }
  if (!session) {
    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
  }
}

function tokenize(normalizedText: string): { x: ort.Tensor; xLength: ort.Tensor } {
  const rawIds: number[] = [];
  for (const ch of normalizedText) {
    const tid = tokensMap[ch];
    if (tid !== undefined) rawIds.push(tid);
  }
  if (rawIds.length === 0) {
    throw new Error("Normalized Tamil text produced zero Rasa-13 tokens.");
  }
  const finalIds = new Array<number>(rawIds.length * 2 + 1).fill(0);
  for (let i = 0; i < rawIds.length; i++) {
    finalIds[i * 2 + 1] = rawIds[i];
  }
  const ids64 = BigInt64Array.from(finalIds.map((v) => BigInt(v)));
  const len64 = BigInt64Array.from([BigInt(finalIds.length)]);
  return {
    x: new ort.Tensor("int64", ids64, [1, finalIds.length]),
    xLength: new ort.Tensor("int64", len64, [1]),
  };
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const {
    id,
    type,
    baseUrl = "/models/sherpa-onnx-vits-rasa-13",
    text = "",
    speakerId = 18,
    emotionId = 4,
    executionProvider = "wasm",
  } = event.data;

  try {
    if (type === "unload") {
      if (session) {
        await session.release();
        session = null;
      }
      self.postMessage({ id, ok: true });
      return;
    }

    if (type === "init") {
      await ensureLoaded(baseUrl, executionProvider);
      self.postMessage({ id, ok: true });
      return;
    }

    if (type === "synthesize") {
      await ensureLoaded(baseUrl, executionProvider);
      if (!session) throw new Error("Rasa-13 TTS worker session not initialized.");

      const allowedChars = new Set(Object.keys(tokensMap));
      const rawChunks = splitIntoTtsChunks(text, 160);
      const normChunks = rawChunks
        .map((c) => normalizeTamilForMmsTts(c, allowedChars))
        .filter((c) => c.length > 0);
      if (normChunks.length === 0) {
        throw new Error("No synthesizable Tamil text.");
      }

      const t0 = performance.now();
      const parts: Float32Array[] = [];
      const pause = new Float32Array(Math.floor(SAMPLE_RATE * 0.16));
      const noiseScale = new ort.Tensor("float32", Float32Array.from([0.667]), []);
      const lengthScale = new ort.Tensor("float32", Float32Array.from([1.0]), []);
      const noiseScaleW = new ort.Tensor("float32", Float32Array.from([0.8]), []);
      const sidTensor = new ort.Tensor("int64", BigInt64Array.from([BigInt(speakerId)]), [1]);
      const emoTensor = new ort.Tensor("int64", BigInt64Array.from([BigInt(emotionId)]), [1]);

      try {
        for (let i = 0; i < normChunks.length; i++) {
          const { x, xLength } = tokenize(normChunks[i]);
          try {
            const outputs = await session.run({
              x,
              x_length: xLength,
              noise_scale: noiseScale,
              length_scale: lengthScale,
              noise_scale_w: noiseScaleW,
              sid: sidTensor,
              emotion_id: emoTensor,
            });
            const wavTensor = outputs.y;
            parts.push(new Float32Array(wavTensor.data as Float32Array));
            if (i < normChunks.length - 1) parts.push(pause);
            wavTensor.dispose();
          } finally {
            x.dispose();
            xLength.dispose();
          }
        }
      } finally {
        noiseScale.dispose();
        lengthScale.dispose();
        noiseScaleW.dispose();
        sidTensor.dispose();
        emoTensor.dispose();
      }

      let totalLen = 0;
      for (const p of parts) totalLen += p.length;
      const full = new Float32Array(totalLen);
      let offset = 0;
      let rmsSq = 0;
      for (const p of parts) {
        full.set(p, offset);
        offset += p.length;
        for (let j = 0; j < p.length; j++) rmsSq += p[j] * p[j];
      }
      const rms = Math.sqrt(rmsSq / Math.max(1, full.length));
      const gain = rms > 1e-4 ? Math.min(3.2, 0.13 / rms) : 1.0;
      let peak = 0;
      for (let j = 0; j < full.length; j++) {
        full[j] *= gain;
        const a = Math.abs(full[j]);
        if (a > peak) peak = a;
      }
      if (peak > 0.94) {
        const s = 0.94 / peak;
        for (let j = 0; j < full.length; j++) full[j] *= s;
      }

      const generationMs = Number((performance.now() - t0).toFixed(2));
      self.postMessage(
        {
          id,
          ok: true,
          waveform: full,
          sampleRate: SAMPLE_RATE,
          generationMs,
          normalizedText: normChunks.join(" "),
        },
        { transfer: [full.buffer] }
      );
    }
  } catch (err) {
    self.postMessage({
      id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
