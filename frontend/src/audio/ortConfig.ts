import * as ort from "onnxruntime-web";

let configured = false;

/**
 * Configure ONNX Runtime Web to load unhashed WASM + JS glue files from local /ort/
 * using single-threaded SIMD execution.
 *
 * Why single-threaded (numThreads = 1, proxy = false):
 * - Avoids Vite bundle worker-URL deadlocks where ort tries to spawn index-*.js as a pthread worker.
 * - Works reliably across desktop & mobile browsers (Chrome, Safari, Edge) over LAN HTTPS.
 * - Cuts browser RAM usage significantly on low-end 4 GB PCs and phones while still running
 *   Silero VAD in <1 ms/frame and MMS-TTS cleanly.
 */
export function configureOrtWeb(): void {
  if (configured) return;
  ort.env.wasm.wasmPaths = "/ort/";
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;
  ort.env.wasm.proxy = false;
  configured = true;
}
