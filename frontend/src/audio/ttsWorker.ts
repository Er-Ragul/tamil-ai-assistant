/**
 * Web Worker entry for Pocket TTS Tamil INT4 ONNX.
 * Note: Pocket TTS Tamil uses a binary SentencePiece tokenizer (tokenizer.model) +
 * INT4 FlowLM + stateful Mimi codec, so browser mode delegates synthesis cleanly to
 * the local backend ONNX Pocket TTS engine (100% local, zero cloud).
 */

interface WorkerRequest {
  id: number;
  type: "init" | "synthesize" | "unload";
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const { id, type } = event.data;
  if (type === "unload" || type === "init") {
    self.postMessage({ id, ok: true });
    return;
  }
  self.postMessage({
    id,
    ok: false,
    error: "Pocket TTS Tamil INT4 runs natively on the local backend ONNX engine; delegating automatically.",
  });
};

