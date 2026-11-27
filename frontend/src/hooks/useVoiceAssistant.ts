/**
 * Core React hook orchestrating the entire local Tamil Voice AI pipeline:
 * Mic -> Web Audio API -> Silero VAD (ONNX Runtime Web) -> WS /ws/conversation
 * -> AI4Bharat IndicConformer INT8 -> llama.cpp Gemma 4 E2B (streaming)
 * -> MMS-TTS Tamil ONNX (browser ONNX Runtime Web or local backend ONNX) -> Web Audio playback.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { encodeWavFromFloat32, MicrophoneCapture } from "../audio/audioCapture";
import { SileroVadEngine, type VadSegmentEvent } from "../audio/sileroVad";
import { MmsTamilBrowserTts } from "../audio/ttsEngine";
import {
  fetchModelsStatus,
  loadBackendModel,
  synthesizeTtsBackend,
  unloadAllBackendModels,
  updateLowMemoryMode,
} from "../services/apiClient";
import { ConversationWsClient, type WsIncomingEvent } from "../services/wsClient";
import {
  DEFAULT_APP_SETTINGS,
  type AppSettings,
  type ChatMessage,
  type ConversationState,
  type ModelsStatusResponse,
  type TimingMetrics,
} from "../types/conversation";

const STORAGE_KEY_SETTINGS = "tamil_voice_ai_settings_v4";

function loadSavedSettings(): AppSettings {
  try {
    const raw = localStorage.getItem(STORAGE_KEY_SETTINGS);
    if (!raw) return DEFAULT_APP_SETTINGS;
    return { ...DEFAULT_APP_SETTINGS, ...JSON.parse(raw) };
  } catch {
    return DEFAULT_APP_SETTINGS;
  }
}

/** Merge multiple 16kHz PCM16 WAV byte buffers (44-byte RIFF headers) into one seamless WAV Blob. */
function mergeWavBuffers(buffers: ArrayBuffer[], sampleRate = 16000): Blob {
  let totalDataBytes = 0;
  const pcmSlices: Uint8Array[] = [];
  for (const buf of buffers) {
    if (buf.byteLength <= 44) continue;
    const slice = new Uint8Array(buf, 44);
    pcmSlices.push(slice);
    totalDataBytes += slice.byteLength;
  }
  const out = new ArrayBuffer(44 + totalDataBytes);
  const view = new DataView(out);
  const writeStr = (off: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + totalDataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, totalDataBytes, true);

  const dst = new Uint8Array(out, 44);
  let offset = 0;
  for (const s of pcmSlices) {
    dst.set(s, offset);
    offset += s.byteLength;
  }
  return new Blob([out], { type: "audio/wav" });
}

async function blobToBase64(blob: Blob): Promise<string> {
  const buf = await blob.arrayBuffer();
  const bytes = new Uint8Array(buf);
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function base64ToArrayBuffer(b64: string): ArrayBuffer {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes.buffer;
}

export function useVoiceAssistant() {
  const [state, setState] = useState<ConversationState>("IDLE");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [settings, setSettings] = useState<AppSettings>(loadSavedSettings);
  const [modelsStatus, setModelsStatus] = useState<ModelsStatusResponse | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [isMicActive, setIsMicActive] = useState(false);
  const [vadProb, setVadProb] = useState(0);
  const [vadSpeaking, setVadSpeaking] = useState(false);
  const [vadProvider, setVadProvider] = useState<"wasm" | "webgpu">("wasm");
  const [browserTtsStatus, setBrowserTtsStatus] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [lastMetrics, setLastMetrics] = useState<TimingMetrics | null>(null);

  const settingsRef = useRef(settings);
  settingsRef.current = settings;
  const messagesRef = useRef(messages);
  messagesRef.current = messages;
  const stateRef = useRef(state);
  stateRef.current = state;

  const wsRef = useRef<ConversationWsClient | null>(null);
  const micRef = useRef<MicrophoneCapture | null>(null);
  const vadRef = useRef<SileroVadEngine | null>(null);
  const ttsRef = useRef<MmsTamilBrowserTts | null>(null);

  const activeTurnIdRef = useRef<string | null>(null);
  const turnStartPerfRef = useRef<number>(0);
  const turnVadMsRef = useRef<number | undefined>(undefined);
  const vadResumeAfterRef = useRef<number>(0);
  const turnChunkBuffersRef = useRef<ArrayBuffer[]>([]);
  const turnChunkSampleRateRef = useRef<number>(24000);
  const turnChunkTempUrlsRef = useRef<string[]>([]);
  const audioObjectUrlsRef = useRef<string[]>([]);

  const refreshModels = useCallback(async () => {
    try {
      const data = await fetchModelsStatus();
      setModelsStatus(data);
    } catch (err) {
      setErrorBanner(
        `Cannot reach local Tamil Voice AI backend: ${err instanceof Error ? err.message : String(err)}`
      );
    }
  }, []);

  const updateSettings = useCallback((patch: Partial<AppSettings>) => {
    setSettings((prev) => {
      const next = { ...prev, ...patch };
      try {
        localStorage.setItem(STORAGE_KEY_SETTINGS, JSON.stringify(next));
      } catch {
        // ignore storage quota
      }
      if (patch.lowMemoryMode !== undefined) {
        void updateLowMemoryMode(patch.lowMemoryMode).then(() => refreshModels()).catch(() => {});
        if (patch.lowMemoryMode && ttsRef.current) {
          void ttsRef.current.unload();
          setBrowserTtsStatus("idle");
        }
      }
      if (vadRef.current) {
        vadRef.current.updateConfig({
          speechThreshold: next.vadThreshold,
          minSpeechDurationMs: next.minSpeechDurationMs,
          silenceDurationMs: next.silenceDurationMs,
        });
      }
      if (micRef.current) {
        micRef.current.updatePreprocessing({
          highPassFilterEnabled: next.highPassFilterEnabled,
          noiseGateEnabled: next.noiseGateEnabled,
        });
      }
      return next;
    });
  }, [refreshModels]);

  const stopSpeakingAndCancel = useCallback(() => {
    activeTurnIdRef.current = null;
    ttsRef.current?.stopPlayback();
    wsRef.current?.sendCancel();
    vadResumeAfterRef.current = Date.now() + 250;
    vadRef.current?.resetState();
    setMessages((prev) => prev.map((m) => (m.streaming ? { ...m, streaming: false } : m)));
    const nextState: ConversationState = isMicActive ? "LISTENING" : "IDLE";
    stateRef.current = nextState;
    setState(nextState);
  }, [isMicActive]);

  const speakBrowserTts = useCallback(
    async (turnId: string, text: string, baseMetrics: TimingMetrics) => {
      if (!settingsRef.current.voicePlaybackEnabled || !text.trim()) {
        const nextState: ConversationState = micRef.current ? "LISTENING" : "IDLE";
        stateRef.current = nextState;
        setState(nextState);
        return;
      }
      if (!ttsRef.current) {
        ttsRef.current = new MmsTamilBrowserTts("/models/sherpa-onnx-vits-rasa-13");
      }

      stateRef.current = "SPEAKING";
      setState("SPEAKING");
      try {
        setBrowserTtsStatus(ttsRef.current.isLoaded ? "ready" : "loading");
        const res = await ttsRef.current.synthesize(
          text,
          settingsRef.current.executionProvider,
          settingsRef.current.ttsEmotionId,
          18
        );
        setBrowserTtsStatus("ready");

        if (activeTurnIdRef.current !== turnId) {
          URL.revokeObjectURL(res.wavBlobUrl);
          return;
        }

        audioObjectUrlsRef.current.push(res.wavBlobUrl);
        // Keep at most 12 cached message audio URLs in memory
        while (audioObjectUrlsRef.current.length > 12) {
          const old = audioObjectUrlsRef.current.shift();
          if (old) URL.revokeObjectURL(old);
        }

        const totalMs = Number((performance.now() - turnStartPerfRef.current).toFixed(2));
        const finalMetrics: TimingMetrics = {
          ...baseMetrics,
          vadDetectionMs: turnVadMsRef.current,
          ttsGenerationMs: res.generationMs,
          endToEndMs: totalMs,
          ttsBackend: "browser-onnx",
        };
        setLastMetrics(finalMetrics);
        setMessages((prev) =>
          prev.map((m) =>
            m.id === `assistant-${turnId}`
              ? { ...m, audioUrl: res.wavBlobUrl, metrics: finalMetrics, streaming: false }
              : m
          )
        );

        ttsRef.current.enqueueBlobUrl(res.wavBlobUrl, res.waveform, res.sampleRate);
        await ttsRef.current.waitForQueueIdle();

        if (settingsRef.current.lowMemoryMode) {
          await ttsRef.current.unload();
          setBrowserTtsStatus("idle");
        }
      } catch (err) {
        // If browser ONNX Runtime Web fails (e.g., mobile RAM cap on 114 MB model),
        // seamlessly run the exact same naklitechie/mms-tts-ta-ONNX model on the local backend.
        console.warn("Browser MMS-TTS ONNX failed, falling back to local backend ONNX:", err);
        setBrowserTtsStatus("error");
        try {
          const backRes = await synthesizeTtsBackend(text);
          if (activeTurnIdRef.current !== turnId) return;
          const wavBlobUrl = URL.createObjectURL(new Blob([backRes.arrayBuffer], { type: "audio/wav" }));
          audioObjectUrlsRef.current.push(wavBlobUrl);
          const totalMs = Number((performance.now() - turnStartPerfRef.current).toFixed(2));
          const fallbackMetrics: TimingMetrics = {
            ...baseMetrics,
            vadDetectionMs: turnVadMsRef.current,
            ttsGenerationMs: backRes.generationMs,
            endToEndMs: totalMs,
            ttsBackend: "backend-onnx",
          };
          setLastMetrics(fallbackMetrics);
          setMessages((prev) =>
            prev.map((m) =>
              m.id === `assistant-${turnId}`
                ? { ...m, audioUrl: wavBlobUrl, metrics: fallbackMetrics, streaming: false }
                : m
            )
          );
          ttsRef.current.enqueueBlobUrl(wavBlobUrl);
          await ttsRef.current.waitForQueueIdle();
        } catch (fallbackErr) {
          setErrorBanner(
            `MMS-TTS Tamil ONNX synthesis failed: ${fallbackErr instanceof Error ? fallbackErr.message : String(fallbackErr)}`
          );
        }
      } finally {
        // Guard 400ms after speaking ends so speaker echo tail doesn't trigger a false utterance
        vadResumeAfterRef.current = Date.now() + 400;
        vadRef.current?.resetState();
        if (activeTurnIdRef.current === turnId) {
          activeTurnIdRef.current = null;
          setState(micRef.current ? "LISTENING" : "IDLE");
        }
      }
    },
    []
  );

  // Initialize WebSocket & periodic model status
  useEffect(() => {
    const client = new ConversationWsClient();
    wsRef.current = client;
    ttsRef.current = new MmsTamilBrowserTts("/models/sherpa-onnx-vits-rasa-13");

    const unsubStatus = client.onStatus((connected) => {
      setWsConnected(connected);
      if (!connected) {
        setErrorBanner((prev) => prev || "WebSocket disconnected from local backend. Reconnecting...");
      } else {
        setErrorBanner((prev) =>
          prev?.includes("WebSocket disconnected") ? null : prev
        );
      }
    });

    const unsubEvent = client.onEvent((ev: WsIncomingEvent) => {
      if (ev.type === "state") {
        if (ev.turn_id && ev.turn_id !== activeTurnIdRef.current) return;
        const st = ev.state as ConversationState;
        if (st === "IDLE" && micRef.current) {
          setState("LISTENING");
        } else {
          setState(st);
        }
        return;
      }

      if (ev.type === "transcript") {
        if (ev.turn_id !== activeTurnIdRef.current) return;
        setMessages((prev) => [
          ...prev,
          {
            id: `user-${ev.turn_id}`,
            role: "user",
            text: ev.text,
            timestamp: Date.now(),
            metrics: {
              vadDetectionMs: turnVadMsRef.current,
              sttRecognitionMs: ev.stt_recognition_ms,
              audioDurationS: ev.audio_duration_s,
            },
          },
        ]);
        return;
      }

      if (ev.type === "llm_delta") {
        if (ev.turn_id !== activeTurnIdRef.current) return;
        const msgId = `assistant-${ev.turn_id}`;
        setMessages((prev) => {
          const exists = prev.some((m) => m.id === msgId);
          if (!exists) {
            return [
              ...prev,
              {
                id: msgId,
                role: "assistant",
                text: ev.token,
                timestamp: Date.now(),
                streaming: true,
              },
            ];
          }
          return prev.map((m) => (m.id === msgId ? { ...m, text: m.text + ev.token } : m));
        });
        return;
      }

      if (ev.type === "llm_done") {
        if (ev.turn_id !== activeTurnIdRef.current) return;
        const msgId = `assistant-${ev.turn_id}`;
        const baseMetrics: TimingMetrics = {
          vadDetectionMs: turnVadMsRef.current,
          sttRecognitionMs: ev.metrics?.stt_recognition_ms,
          audioDurationS: ev.metrics?.audio_duration_s,
          llmFirstTokenMs: ev.metrics?.llm_first_token_ms,
          llmCompletionMs: ev.metrics?.llm_completion_ms,
        };
        setMessages((prev) => {
          const exists = prev.some((m) => m.id === msgId);
          if (!exists) {
            return [
              ...prev,
              {
                id: msgId,
                role: "assistant",
                text: ev.text,
                timestamp: Date.now(),
                metrics: baseMetrics,
                streaming: false,
              },
            ];
          }
          return prev.map((m) =>
            m.id === msgId ? { ...m, text: ev.text, metrics: baseMetrics, streaming: false } : m
          );
        });

        if (
          settingsRef.current.voicePlaybackEnabled &&
          settingsRef.current.ttsExecutionMode === "browser-onnx"
        ) {
          void speakBrowserTts(ev.turn_id, ev.text, baseMetrics);
        } else if (!settingsRef.current.voicePlaybackEnabled) {
          const totalMs = Number((performance.now() - turnStartPerfRef.current).toFixed(2));
          setLastMetrics({ ...baseMetrics, endToEndMs: totalMs });
        }
        return;
      }

      if (ev.type === "tts_chunk") {
        if (ev.turn_id !== activeTurnIdRef.current) return;
        const buf = base64ToArrayBuffer(ev.audio_base64);
        turnChunkBuffersRef.current.push(buf);
        turnChunkSampleRateRef.current = ev.sample_rate || 24000;
        const chunkUrl = URL.createObjectURL(new Blob([buf], { type: "audio/wav" }));
        turnChunkTempUrlsRef.current.push(chunkUrl);

        stateRef.current = "SPEAKING";
        setState("SPEAKING");
        ttsRef.current?.enqueueBlobUrl(chunkUrl);
        return;
      }

      if (ev.type === "tts_audio") {
        if (ev.turn_id !== activeTurnIdRef.current) return;
        const buf = base64ToArrayBuffer(ev.audio_base64);
        const blobUrl = URL.createObjectURL(new Blob([buf], { type: "audio/wav" }));
        audioObjectUrlsRef.current.push(blobUrl);

        const totalMs = Number((performance.now() - turnStartPerfRef.current).toFixed(2));
        const finalMetrics: TimingMetrics = {
          vadDetectionMs: turnVadMsRef.current,
          sttRecognitionMs: ev.metrics?.stt_recognition_ms,
          llmFirstTokenMs: ev.metrics?.llm_first_token_ms,
          llmCompletionMs: ev.metrics?.llm_completion_ms,
          ttsGenerationMs: ev.tts_generation_ms,
          endToEndMs: totalMs,
          ttsBackend: "backend-onnx",
        };
        setLastMetrics(finalMetrics);
        setMessages((prev) =>
          prev.map((m) =>
            m.id === `assistant-${ev.turn_id}` ? { ...m, audioUrl: blobUrl, metrics: finalMetrics } : m
          )
        );

        stateRef.current = "SPEAKING";
        setState("SPEAKING");
        ttsRef.current?.enqueueBlobUrl(blobUrl);
        void ttsRef.current?.waitForQueueIdle().finally(() => {
          vadResumeAfterRef.current = Date.now() + 400;
          vadRef.current?.resetState();
          if (activeTurnIdRef.current === ev.turn_id) {
            activeTurnIdRef.current = null;
            const nextState: ConversationState = micRef.current ? "LISTENING" : "IDLE";
            stateRef.current = nextState;
            setState(nextState);
          }
        });
        return;
      }

      if (ev.type === "turn_complete") {
        if (ev.turn_id !== activeTurnIdRef.current) return;

        // If real-time backend-onnx tts_chunk messages arrived, merge them into one Replay URL
        // and wait until the streaming audio queue finishes speaking before resuming VAD!
        if (turnChunkBuffersRef.current.length > 0) {
          const mergedBlob = mergeWavBuffers(turnChunkBuffersRef.current, turnChunkSampleRateRef.current);
          const mergedUrl = URL.createObjectURL(mergedBlob);
          audioObjectUrlsRef.current.push(mergedUrl);
          while (audioObjectUrlsRef.current.length > 12) {
            const old = audioObjectUrlsRef.current.shift();
            if (old) URL.revokeObjectURL(old);
          }
          const totalMs = Number((performance.now() - turnStartPerfRef.current).toFixed(2));
          const finalMetrics: TimingMetrics = {
            vadDetectionMs: turnVadMsRef.current,
            sttRecognitionMs: ev.metrics?.stt_recognition_ms,
            llmFirstTokenMs: ev.metrics?.llm_first_token_ms,
            llmCompletionMs: ev.metrics?.llm_completion_ms,
            ttsGenerationMs: ev.metrics?.tts_generation_ms,
            endToEndMs: totalMs,
            ttsBackend: "backend-onnx",
          };
          setLastMetrics(finalMetrics);
          setMessages((prev) =>
            prev.map((m) =>
              m.id === `assistant-${ev.turn_id}`
                ? { ...m, audioUrl: mergedUrl, metrics: finalMetrics, streaming: false }
                : m
            )
          );

          const tempUrls = turnChunkTempUrlsRef.current.splice(0);
          turnChunkBuffersRef.current = [];
          void ttsRef.current?.waitForQueueIdle().finally(() => {
            tempUrls.forEach((u) => URL.revokeObjectURL(u));
            vadResumeAfterRef.current = Date.now() + 400;
            vadRef.current?.resetState();
            if (activeTurnIdRef.current === ev.turn_id) {
              activeTurnIdRef.current = null;
              const nextState: ConversationState = micRef.current ? "LISTENING" : "IDLE";
              stateRef.current = nextState;
              setState(nextState);
            }
          });
          return;
        }

        if (
          !settingsRef.current.voicePlaybackEnabled ||
          settingsRef.current.ttsExecutionMode !== "browser-onnx"
        ) {
          activeTurnIdRef.current = null;
          const nextState: ConversationState = micRef.current ? "LISTENING" : "IDLE";
          stateRef.current = nextState;
          setState(nextState);
        }
        return;
      }

      if (ev.type === "error") {
        setErrorBanner(ev.message);
        if (ev.turn_id === activeTurnIdRef.current) {
          activeTurnIdRef.current = null;
        }
        setState(micRef.current ? "LISTENING" : "ERROR");
      }
    });

    client.connect();
    void refreshModels();
    const interval = window.setInterval(() => void refreshModels(), 15000);

    return () => {
      window.clearInterval(interval);
      unsubStatus();
      unsubEvent();
      client.disconnect();
      micRef.current?.stop();
      void vadRef.current?.dispose();
      void ttsRef.current?.unload();
      audioObjectUrlsRef.current.forEach((u) => URL.revokeObjectURL(u));
    };
  }, [refreshModels, speakBrowserTts]);

  const buildHistoryPayload = () =>
    messagesRef.current
      .filter((m) => m.text.trim().length > 0 && !m.streaming)
      .slice(-16)
      .map((m) => ({ role: m.role, content: m.text }));

  const handleVadSpeechSegment = useCallback(async (segment: VadSegmentEvent) => {
    // Allow natural barge-in: speaking interrupts ongoing playback or generation
    if (stateRef.current === "SPEAKING" || stateRef.current === "GENERATING_RESPONSE") {
      ttsRef.current?.stopPlayback();
      wsRef.current?.sendCancel();
    }

    if (!wsRef.current?.isConnected) {
      setErrorBanner("Not connected to local backend WebSocket. Please check that FastAPI is running.");
      return;
    }

    setErrorBanner(null);
    turnChunkBuffersRef.current = [];
    turnChunkTempUrlsRef.current.splice(0).forEach((u) => URL.revokeObjectURL(u));
    const turnId = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    activeTurnIdRef.current = turnId;
    turnStartPerfRef.current = performance.now();
    turnVadMsRef.current = segment.avgVadInferenceMs;
    stateRef.current = "PROCESSING_SPEECH";
    setState("PROCESSING_SPEECH");

    const wavBlob = encodeWavFromFloat32(segment.audio16k, 16000);
    const audioBase64 = await blobToBase64(wavBlob);

    wsRef.current.send({
      type: "audio_utterance",
      turn_id: turnId,
      audio_base64: audioBase64,
      history: buildHistoryPayload(),
      settings: {
        temperature: settingsRef.current.llmTemperature,
        max_tokens: settingsRef.current.llmMaxTokens,
        tts_mode: settingsRef.current.ttsExecutionMode,
        speaker_id: 18,
        emotion_id: settingsRef.current.ttsEmotionId,
        voice_playback: settingsRef.current.voicePlaybackEnabled,
        low_memory_mode: settingsRef.current.lowMemoryMode,
      },
    });
  }, []);

  const startListening = useCallback(async () => {
    setErrorBanner(null);
    // Unlock Web Audio playback synchronously inside the user's tap/click gesture
    ttsRef.current?.unlockAudio();

    // Interrupt assistant immediately if user taps mic while speaking
    if (stateRef.current === "SPEAKING" || stateRef.current === "GENERATING_RESPONSE") {
      ttsRef.current?.stopPlayback();
      wsRef.current?.sendCancel();
      activeTurnIdRef.current = null;
    }

    let mic: MicrophoneCapture | null = null;
    try {
      // 1. Acquire microphone FIRST synchronously within user click gesture (required by Safari/Chrome mobile)
      mic = new MicrophoneCapture({
        targetSampleRate: 16000,
        frameSize: 512,
        highPassFilterEnabled: settingsRef.current.highPassFilterEnabled,
        noiseGateEnabled: settingsRef.current.noiseGateEnabled,
        onFrame: (frame) => {
          // Pause Silero VAD while busy/speaking (plus brief echo-tail cooldown) so the assistant's
          // own speaker output never triggers self-interruption or self-transcription.
          // Users can interrupt immediately at any moment via the Stop Speaking button or Mic Orb.
          if (stateRef.current !== "LISTENING") return;
          if (Date.now() < vadResumeAfterRef.current) return;
          if (!vadRef.current?.isLoaded) return;
          vadRef.current.pushFrame(frame);
        },
        onError: (err) => {
          setErrorBanner(err.message);
          setState("ERROR");
        },
      });

      await mic.start();
      micRef.current = mic;
      setIsMicActive(true);
      setState("LISTENING");

      // 2. Initialize Silero VAD ONNX Runtime Web (loads local /ort/ WASM + /models/silero-vad/onnx/model.onnx)
      if (!vadRef.current) {
        vadRef.current = new SileroVadEngine(
          {
            modelUrl: "/models/silero-vad/onnx/model.onnx",
            executionProvider: settingsRef.current.executionProvider,
            speechThreshold: settingsRef.current.vadThreshold,
            minSpeechDurationMs: settingsRef.current.minSpeechDurationMs,
            silenceDurationMs: settingsRef.current.silenceDurationMs,
          },
          {
            onSpeechStart: () => {
              setVadSpeaking(true);
            },
            onSpeechEnd: (seg) => {
              setVadSpeaking(false);
              void handleVadSpeechSegment(seg);
            },
            onProbability: (prob, speaking) => {
              setVadProb(prob);
              setVadSpeaking(speaking);
            },
            onProviderResolved: (provider, fallbackReason) => {
              setVadProvider(provider);
              if (fallbackReason) setErrorBanner(fallbackReason);
            },
          }
        );
      }

      if (!vadRef.current.isLoaded) {
        await vadRef.current.init();
      } else {
        vadRef.current.resetState();
      }
    } catch (err) {
      if (mic) {
        mic.stop();
        if (micRef.current === mic) micRef.current = null;
      }
      const msg = err instanceof Error ? err.message : String(err);
      setErrorBanner(msg);
      setIsMicActive(false);
      setState("ERROR");
    }
  }, [handleVadSpeechSegment]);

  const stopListening = useCallback(async () => {
    if (micRef.current) {
      micRef.current.stop();
      micRef.current = null;
    }
    setIsMicActive(false);
    setVadProb(0);
    setVadSpeaking(false);
    if (vadRef.current) {
      await vadRef.current.flush();
    }
    if (stateRef.current === "LISTENING") {
      setState("IDLE");
    }
  }, []);

  const sendTextMessage = useCallback((text: string) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    // Unlock Web Audio playback synchronously inside the user's send click/Enter gesture
    ttsRef.current?.unlockAudio();
    if (!wsRef.current?.isConnected) {
      setErrorBanner("Not connected to local backend WebSocket.");
      return;
    }

    setErrorBanner(null);
    ttsRef.current?.stopPlayback();
    wsRef.current.sendCancel();
    turnChunkBuffersRef.current = [];
    turnChunkTempUrlsRef.current.splice(0).forEach((u) => URL.revokeObjectURL(u));

    const turnId = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    activeTurnIdRef.current = turnId;
    turnStartPerfRef.current = performance.now();
    turnVadMsRef.current = undefined;

    setMessages((prev) => [
      ...prev,
      {
        id: `user-${turnId}`,
        role: "user",
        text: trimmed,
        timestamp: Date.now(),
      },
    ]);
    setState("GENERATING_RESPONSE");

    wsRef.current.send({
      type: "text_message",
      turn_id: turnId,
      text: trimmed,
      history: buildHistoryPayload(),
      settings: {
        temperature: settingsRef.current.llmTemperature,
        max_tokens: settingsRef.current.llmMaxTokens,
        tts_mode: settingsRef.current.ttsExecutionMode,
        speaker_id: 18,
        emotion_id: settingsRef.current.ttsEmotionId,
        voice_playback: settingsRef.current.voicePlaybackEnabled,
        low_memory_mode: settingsRef.current.lowMemoryMode,
      },
    });
  }, []);

  const clearConversation = useCallback(() => {
    stopSpeakingAndCancel();
    audioObjectUrlsRef.current.forEach((u) => URL.revokeObjectURL(u));
    audioObjectUrlsRef.current = [];
    setMessages([]);
    setLastMetrics(null);
    setErrorBanner(null);
  }, [stopSpeakingAndCancel]);

  const triggerLoadModel = useCallback(
    async (modelId: string) => {
      setErrorBanner(null);
      try {
        const res = await loadBackendModel(modelId);
        setModelsStatus(res);
      } catch (err) {
        setErrorBanner(err instanceof Error ? err.message : String(err));
        await refreshModels();
      }
    },
    [refreshModels]
  );

  const triggerUnloadAll = useCallback(async () => {
    stopSpeakingAndCancel();
    await ttsRef.current?.unload();
    setBrowserTtsStatus("idle");
    try {
      const res = await unloadAllBackendModels();
      setModelsStatus(res);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    }
  }, [stopSpeakingAndCancel]);

  return {
    state,
    messages,
    settings,
    modelsStatus,
    wsConnected,
    isMicActive,
    vadProb,
    vadSpeaking,
    vadProvider,
    browserTtsStatus,
    errorBanner,
    lastMetrics,
    clearError: () => setErrorBanner(null),
    updateSettings,
    startListening,
    stopListening,
    stopSpeakingAndCancel,
    sendTextMessage,
    clearConversation,
    refreshModels,
    triggerLoadModel,
    triggerUnloadAll,
  };
}
