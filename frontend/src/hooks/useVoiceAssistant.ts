/**
 * Core React hook orchestrating the local Tamil Voice AI pipeline over full-duplex Binary WebSocket:
 * Mic -> continuous 16 kHz binary PCM WebSocket frames + Silero VAD (ONNX Runtime Web)
 * -> Binary WebSocket (/ws/conversation)
 * -> Parakeet-Tamil-Kili INT8 STT -> Local NLP State Processor + llama.cpp LLM
 * -> Streaming Ninada v5.1.2 24 kHz ONNX TTS -> gapless Web Audio binary PCM playback.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { encodeWavFromFloat32, MicrophoneCapture } from "../audio/audioCapture";
import { SileroVadEngine, type VadSegmentEvent } from "../audio/sileroVad";
import { extractReadyStreamingPhrases } from "../audio/tamilNormalizer";
import { MmsTamilBrowserTts } from "../audio/ttsEngine";
import {
  fetchHealth,
  fetchModelsStatus,
  loadBackendModel,
  synthesizeTtsBackend,
  unloadAllBackendModels,
  updateLowMemoryMode,
} from "../services/apiClient";
import {
  VoiceWebSocketClient,
  type WsIncomingEvent,
  type WsStatusSnapshot,
} from "../services/wsClient";
import {
  DEFAULT_APP_SETTINGS,
  type AppSettings,
  type ChatMessage,
  type ConversationState,
  type ModelsStatusResponse,
  type TimingMetrics,
} from "../types/conversation";

const STORAGE_KEY_SETTINGS = "tamil_voice_ai_settings_v10";
const LEGACY_STORAGE_KEYS = [
  "tamil_voice_ai_settings_v9",
  "tamil_voice_ai_settings_v8",
  "tamil_voice_ai_settings_v7",
  "tamil_voice_ai_settings_v6",
  "tamil_voice_ai_settings_v5",
  "tamil_voice_ai_settings_v4",
];

function loadSavedSettings(): AppSettings {
  try {
    const raw = localStorage.getItem(STORAGE_KEY_SETTINGS);
    if (raw) {
      return { ...DEFAULT_APP_SETTINGS, ...JSON.parse(raw) };
    }
    for (const legacyKey of LEGACY_STORAGE_KEYS) {
      const legacy = localStorage.getItem(legacyKey);
      if (legacy) {
        const parsed = JSON.parse(legacy) as Partial<AppSettings>;
        const migrated: AppSettings = {
          ...DEFAULT_APP_SETTINGS,
          ...parsed,
          ttsSpeakerId: DEFAULT_APP_SETTINGS.ttsSpeakerId,
          ttsEmotionId: DEFAULT_APP_SETTINGS.ttsEmotionId,
          ttsExecutionMode: DEFAULT_APP_SETTINGS.ttsExecutionMode,
          llmTemperature: DEFAULT_APP_SETTINGS.llmTemperature,
          llmMaxTokens: DEFAULT_APP_SETTINGS.llmMaxTokens,
          ttsLengthScale: DEFAULT_APP_SETTINGS.ttsLengthScale,
          ttsVolumeBoost: DEFAULT_APP_SETTINGS.ttsVolumeBoost,
        };
        localStorage.setItem(STORAGE_KEY_SETTINGS, JSON.stringify(migrated));
        return migrated;
      }
    }
    return DEFAULT_APP_SETTINGS;
  } catch {
    return DEFAULT_APP_SETTINGS;
  }
}

/** Merge multiple PCM16 WAV byte buffers (44-byte RIFF headers) into one seamless WAV Blob. */
function mergeWavBuffers(buffers: ArrayBuffer[], sampleRate = 24000): Blob {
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

const INITIAL_WS_STATUS: WsStatusSnapshot = {
  connected: false,
  phase: "disconnected",
  sessionId: null,
  hasRemoteAudio: false,
  hasMicTrack: false,
};

export function useVoiceAssistant() {
  const [state, setState] = useState<ConversationState>("IDLE");
  const [aiTitle, setAiTitle] = useState<string>("Tamil Voice AI");
  const [callEnded, setCallEnded] = useState<boolean>(false);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [settings, setSettings] = useState<AppSettings>(loadSavedSettings);
  const [modelsStatus, setModelsStatus] = useState<ModelsStatusResponse | null>(null);
  const [wsStatus, setWsStatus] = useState<WsStatusSnapshot>(INITIAL_WS_STATUS);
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

  const wsClientRef = useRef<VoiceWebSocketClient | null>(null);
  const micRef = useRef<MicrophoneCapture | null>(null);
  const vadRef = useRef<SileroVadEngine | null>(null);
  const ttsRef = useRef<MmsTamilBrowserTts | null>(null);

  const activeTurnIdRef = useRef<string | null>(null);
  const turnStartPerfRef = useRef<number>(0);
  const turnVadMsRef = useRef<number | undefined>(undefined);
  const vadResumeAfterRef = useRef<number>(0);
  const waitingDrainTurnRef = useRef<string | null>(null);
  const pendingEndSessionTurnRef = useRef<string | null>(null);
  const endSessionTimerRef = useRef<number | null>(null);
  const userResponseWaitSecondsRef = useRef<number>(5);
  const standbyTimeoutSecondsRef = useRef<number>(12);
  const activePersonaRef = useRef<string>("GENERAL_ASSISTANT");
  const hasIntroducedRef = useRef<boolean>(false);
  const inStandbyRef = useRef<boolean>(false);
  const silenceWaitTimerRef = useRef<number | null>(null);
  const silencePromptCountRef = useRef<number>(0);
  const drainFallbackTimerRef = useRef<number | null>(null);
  const turnChunkBuffersRef = useRef<ArrayBuffer[]>([]);
  const turnChunkTempUrlsRef = useRef<string[]>([]);
  const audioObjectUrlsRef = useRef<string[]>([]);

  // Real-time 2–3 word streaming state for optional browser-onnx mode
  const browserStreamBufRef = useRef<string>("");
  const browserStreamFirstPendingRef = useRef<boolean>(true);
  const browserStreamPrevMidSentenceRef = useRef<boolean>(false);
  const browserStreamChainRef = useRef<Promise<void>>(Promise.resolve());
  const browserStreamGenMsRef = useRef<number>(0);
  const browserStreamPcmChunksRef = useRef<Float32Array[]>([]);
  const browserStreamHasChunksRef = useRef<boolean>(false);

  const clearDrainTimer = useCallback(() => {
    if (drainFallbackTimerRef.current !== null) {
      window.clearTimeout(drainFallbackTimerRef.current);
      drainFallbackTimerRef.current = null;
    }
  }, []);

  const clearSilenceTimer = useCallback(() => {
    if (silenceWaitTimerRef.current !== null) {
      window.clearTimeout(silenceWaitTimerRef.current);
      silenceWaitTimerRef.current = null;
    }
  }, []);

  const scheduleSilenceTimer = useCallback(() => {
    clearSilenceTimer();
    const isGeneral = activePersonaRef.current === "GENERAL_ASSISTANT";
    const waitSec = isGeneral
      ? standbyTimeoutSecondsRef.current
      : userResponseWaitSecondsRef.current;
    if (!Number.isFinite(waitSec) || waitSec <= 0) return;
    if (!micRef.current || !wsClientRef.current?.isConnected) return;
    if (pendingEndSessionTurnRef.current || inStandbyRef.current) return;
    if (stateRef.current !== "LISTENING" || activeTurnIdRef.current !== null) return;

    silenceWaitTimerRef.current = window.setTimeout(() => {
      silenceWaitTimerRef.current = null;
      if (!micRef.current || !wsClientRef.current?.isConnected) return;
      if (pendingEndSessionTurnRef.current || inStandbyRef.current) return;
      if (stateRef.current !== "LISTENING" || activeTurnIdRef.current !== null) return;
      if (vadRef.current?.isInSpeech) return;

      const nextCount = silencePromptCountRef.current + 1;
      silencePromptCountRef.current = nextCount;
      const turnId = `silence-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      activeTurnIdRef.current = turnId;
      turnStartPerfRef.current = performance.now();
      turnVadMsRef.current = undefined;
      if (isGeneral) {
        inStandbyRef.current = true;
        stateRef.current = "STANDBY";
        setState("STANDBY");
      } else {
        stateRef.current = "SPEAKING";
        setState("SPEAKING");
      }

      const history = messagesRef.current
        .filter((m) => m.text.trim().length > 0 && !m.streaming && !m.clarification)
        .slice(-16)
        .map((m) => ({ role: m.role, content: m.text }));
      const turnSettings = {
        tts_mode: settingsRef.current.ttsExecutionMode,
        voice_playback: settingsRef.current.voicePlaybackEnabled,
        low_memory_mode: settingsRef.current.lowMemoryMode,
      };
      wsClientRef.current.sendSilenceTimeout(turnId, nextCount, waitSec, history, turnSettings);
    }, Math.round(waitSec * 1000));
  }, [clearSilenceTimer]);

  const muteMicrophoneOnly = useCallback(() => {
    clearSilenceTimer();
    wsClientRef.current?.setMicStreamingActive(false);
    if (micRef.current) {
      micRef.current.stop();
      micRef.current = null;
    }
    vadRef.current?.resetState();
    setIsMicActive(false);
    setVadProb(0);
    setVadSpeaking(false);
  }, [clearSilenceTimer]);

  const finishSpeakingTurn = useCallback(
    (turnId: string) => {
      clearDrainTimer();
      clearSilenceTimer();
      if (waitingDrainTurnRef.current === turnId) {
        waitingDrainTurnRef.current = null;
      }
      vadRef.current?.setBargeInMode(false);
      // If backend signaled end_session (booking/reschedule/cancel/revoke completed or goodbye),
      // close the WebSocket session cleanly after final audio finishes and prepare for a fresh call!
      if (pendingEndSessionTurnRef.current === turnId) {
        pendingEndSessionTurnRef.current = null;
        activeTurnIdRef.current = null;
        muteMicrophoneOnly();
        if (endSessionTimerRef.current !== null) {
          window.clearTimeout(endSessionTimerRef.current);
        }
        endSessionTimerRef.current = window.setTimeout(() => {
          endSessionTimerRef.current = null;
          wsClientRef.current?.disconnect();
          setCallEnded(true);
          stateRef.current = "IDLE";
          setState("IDLE");
        }, 450);
        return;
      }
      // Do not wipe VAD if user already started speaking right as AI finished!
      if (!vadRef.current?.isInSpeech) {
        vadResumeAfterRef.current = Date.now() + 150;
      }
      if (activeTurnIdRef.current === turnId) {
        activeTurnIdRef.current = null;
        const nextState: ConversationState = !micRef.current
          ? "IDLE"
          : inStandbyRef.current
            ? "STANDBY"
            : "LISTENING";
        stateRef.current = nextState;
        setState(nextState);
        if (nextState === "LISTENING") {
          scheduleSilenceTimer();
        }
      }
    },
    [clearDrainTimer, clearSilenceTimer, muteMicrophoneOnly, scheduleSilenceTimer]
  );

  const refreshHealthTitle = useCallback(async () => {
    try {
      const h = await fetchHealth();
      if (h.ai_title && h.ai_title.trim()) {
        const title = h.ai_title.trim();
        setAiTitle(title);
        document.title = title;
      }
      if (typeof h.user_response_wait_seconds === "number" && Number.isFinite(h.user_response_wait_seconds)) {
        userResponseWaitSecondsRef.current = Math.max(0, h.user_response_wait_seconds);
      }
      if (typeof h.standby_timeout_seconds === "number" && Number.isFinite(h.standby_timeout_seconds)) {
        standbyTimeoutSecondsRef.current = Math.max(0, h.standby_timeout_seconds);
      }
      if (typeof h.persona === "string" && h.persona.trim()) {
        activePersonaRef.current = h.persona.trim().toUpperCase();
      }
      const patch: Partial<AppSettings> = {};
      if (typeof h.tts_speaker_id === "number" && Number.isFinite(h.tts_speaker_id)) {
        patch.ttsSpeakerId = Math.max(0, Math.round(h.tts_speaker_id));
      }
      if (typeof h.tts_emotion_id === "number" && Number.isFinite(h.tts_emotion_id)) {
        patch.ttsEmotionId = Math.max(0, Math.round(h.tts_emotion_id));
      }
      if (typeof h.tts_length_scale === "number" && Number.isFinite(h.tts_length_scale)) {
        patch.ttsLengthScale = Math.max(0.5, Math.min(2.0, h.tts_length_scale));
      } else if (typeof h.tts_voice_speed === "number" && Number.isFinite(h.tts_voice_speed) && h.tts_voice_speed > 0) {
        patch.ttsLengthScale = Math.max(0.5, Math.min(2.0, Number((1.0 / h.tts_voice_speed).toFixed(3))));
      }
      if (Object.keys(patch).length > 0) {
        settingsRef.current = { ...settingsRef.current, ...patch };
        setSettings((prev) => {
          const changed = Object.entries(patch).some(
            ([k, v]) => prev[k as keyof AppSettings] !== v
          );
          return changed ? { ...prev, ...patch } : prev;
        });
      }
    } catch {
      // keep current title & config
    }
  }, []);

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

  const updateSettings = useCallback(
    (patch: Partial<AppSettings>) => {
      setSettings((prev) => {
        const next = { ...prev, ...patch };
        try {
          localStorage.setItem(STORAGE_KEY_SETTINGS, JSON.stringify(next));
        } catch {
          // ignore storage quota
        }
        if (patch.lowMemoryMode !== undefined) {
          void updateLowMemoryMode(patch.lowMemoryMode)
            .then(() => refreshModels())
            .catch(() => {});
          if (patch.lowMemoryMode && ttsRef.current) {
            void ttsRef.current.unload();
            setBrowserTtsStatus("idle");
          }
        }
        if (patch.ttsVolumeBoost !== undefined) {
          ttsRef.current?.setPlaybackGain(next.ttsVolumeBoost);
        }
        if (patch.ttsLengthScale !== undefined || patch.ttsExecutionMode !== undefined) {
          // Keep Web Audio playbackRate at 1.0 in backend-onnx mode so Ninada's neural length_scale
          // controls speed natively without pitch-shifting or cancelling out .env TTS_VOICE_SPEED!
          ttsRef.current?.setPlaybackRate(
            next.ttsExecutionMode === "browser-onnx" ? 1.0 / next.ttsLengthScale : 1.0
          );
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
    },
    [refreshModels]
  );

  const resetBrowserStreamState = useCallback(() => {
    browserStreamBufRef.current = "";
    browserStreamFirstPendingRef.current = true;
    browserStreamPrevMidSentenceRef.current = false;
    browserStreamGenMsRef.current = 0;
    browserStreamPcmChunksRef.current = [];
    browserStreamHasChunksRef.current = false;
  }, []);

  const enqueueBrowserStreamPhrase = useCallback((turnId: string, phrase: string) => {
    const cleaned = phrase.replace(/\*\*|__|`/g, "").trim();
    if (!cleaned) return;
    browserStreamHasChunksRef.current = true;
    browserStreamChainRef.current = browserStreamChainRef.current.then(async () => {
      if (activeTurnIdRef.current !== turnId || !settingsRef.current.voicePlaybackEnabled) return;
      if (!ttsRef.current) {
        ttsRef.current = new MmsTamilBrowserTts("/models/pocket-tts-tamil-onnx-int4");
      }
      try {
        setBrowserTtsStatus(ttsRef.current.isLoaded ? "ready" : "loading");
        const res = await ttsRef.current.synthesize(
          cleaned,
          settingsRef.current.executionProvider,
          settingsRef.current.ttsEmotionId,
          settingsRef.current.ttsSpeakerId,
          settingsRef.current.ttsLengthScale,
          browserStreamPrevMidSentenceRef.current
        );
        setBrowserTtsStatus("ready");
        if (activeTurnIdRef.current !== turnId) {
          URL.revokeObjectURL(res.wavBlobUrl);
          return;
        }
        browserStreamPrevMidSentenceRef.current = !/[.?!,]$/.test(res.normalizedText);
        browserStreamGenMsRef.current += res.generationMs;
        browserStreamPcmChunksRef.current.push(res.waveform);
        turnChunkTempUrlsRef.current.push(res.wavBlobUrl);
        stateRef.current = "SPEAKING";
        setState("SPEAKING");
        ttsRef.current.enqueueWaveform(res.waveform, res.sampleRate, res.wavBlobUrl);
      } catch (err) {
        console.warn("Browser streaming TTS chunk failed, falling back to backend:", err);
        setBrowserTtsStatus("error");
        try {
          const backRes = await synthesizeTtsBackend(
            cleaned,
            undefined,
            settingsRef.current.ttsLengthScale,
            settingsRef.current.ttsSpeakerId,
            settingsRef.current.ttsEmotionId
          );
          if (activeTurnIdRef.current !== turnId) return;
          const wavBlobUrl = URL.createObjectURL(new Blob([backRes.arrayBuffer], { type: "audio/wav" }));
          turnChunkTempUrlsRef.current.push(wavBlobUrl);
          turnChunkBuffersRef.current.push(backRes.arrayBuffer);
          browserStreamGenMsRef.current += backRes.generationMs;
          stateRef.current = "SPEAKING";
          setState("SPEAKING");
          ttsRef.current?.enqueueWavBuffer(backRes.arrayBuffer, wavBlobUrl);
        } catch (fallbackErr) {
          console.warn("Backend fallback chunk failed:", fallbackErr);
        }
      }
    });
  }, []);

  const finalizeBrowserStreamTurn = useCallback(
    async (turnId: string, fullText: string, baseMetrics: TimingMetrics) => {
      if (!settingsRef.current.voicePlaybackEnabled || !fullText.trim()) {
        finishSpeakingTurn(turnId);
        return;
      }

      const tail = browserStreamBufRef.current.trim();
      browserStreamBufRef.current = "";
      if (tail) {
        enqueueBrowserStreamPhrase(turnId, tail);
      } else if (!browserStreamHasChunksRef.current) {
        enqueueBrowserStreamPhrase(turnId, fullText);
      }

      try {
        await browserStreamChainRef.current;
        if (activeTurnIdRef.current !== turnId) return;

        let replayUrl: string | undefined;
        if (browserStreamPcmChunksRef.current.length > 0) {
          const chunks = browserStreamPcmChunksRef.current;
          let totalLen = 0;
          for (const c of chunks) totalLen += c.length;
          const merged = new Float32Array(totalLen);
          let off = 0;
          for (const c of chunks) {
            merged.set(c, off);
            off += c.length;
          }
          replayUrl = URL.createObjectURL(encodeWavFromFloat32(merged, 24000));
        } else if (turnChunkBuffersRef.current.length > 0) {
          replayUrl = URL.createObjectURL(mergeWavBuffers(turnChunkBuffersRef.current, 24000));
        }

        if (replayUrl) {
          audioObjectUrlsRef.current.push(replayUrl);
          while (audioObjectUrlsRef.current.length > 12) {
            const old = audioObjectUrlsRef.current.shift();
            if (old) URL.revokeObjectURL(old);
          }
        }

        const totalMs = Number((performance.now() - turnStartPerfRef.current).toFixed(2));
        const finalMetrics: TimingMetrics = {
          ...baseMetrics,
          vadDetectionMs: turnVadMsRef.current,
          ttsGenerationMs: Number(browserStreamGenMsRef.current.toFixed(2)),
          endToEndMs: totalMs,
          ttsBackend: "browser-onnx",
        };
        setLastMetrics(finalMetrics);
        setMessages((prev) =>
          prev.map((m) =>
            m.id === `assistant-${turnId}`
              ? { ...m, audioUrl: replayUrl ?? m.audioUrl, metrics: finalMetrics, streaming: false }
              : m
          )
        );

        await ttsRef.current?.waitForQueueIdle();
        if (settingsRef.current.lowMemoryMode) {
          await ttsRef.current?.unload();
          setBrowserTtsStatus("idle");
        }
      } finally {
        turnChunkTempUrlsRef.current.splice(0).forEach((u) => URL.revokeObjectURL(u));
        turnChunkBuffersRef.current = [];
        resetBrowserStreamState();
        finishSpeakingTurn(turnId);
      }
    },
    [enqueueBrowserStreamPhrase, finishSpeakingTurn, resetBrowserStreamState]
  );

  const stopSpeakingAndCancel = useCallback(() => {
    activeTurnIdRef.current = null;
    waitingDrainTurnRef.current = null;
    clearDrainTimer();
    clearSilenceTimer();
    resetBrowserStreamState();
    ttsRef.current?.stopPlayback();
    wsClientRef.current?.sendCancel();
    vadResumeAfterRef.current = Date.now() + 250;
    vadRef.current?.resetState();
    setMessages((prev) => prev.map((m) => (m.streaming ? { ...m, streaming: false } : m)));
    const nextState: ConversationState = isMicActive ? "LISTENING" : "IDLE";
    stateRef.current = nextState;
    setState(nextState);
  }, [clearDrainTimer, isMicActive, resetBrowserStreamState]);

  const speakBrowserTts = useCallback(
    async (turnId: string, text: string, baseMetrics: TimingMetrics) => {
      if (!settingsRef.current.voicePlaybackEnabled || !text.trim()) {
        finishSpeakingTurn(turnId);
        return;
      }
      if (!ttsRef.current) {
        ttsRef.current = new MmsTamilBrowserTts("/models/pocket-tts-tamil-onnx-int4");
      }

      stateRef.current = "SPEAKING";
      setState("SPEAKING");
      try {
        setBrowserTtsStatus(ttsRef.current.isLoaded ? "ready" : "loading");
        const res = await ttsRef.current.synthesize(
          text,
          settingsRef.current.executionProvider,
          settingsRef.current.ttsEmotionId,
          settingsRef.current.ttsSpeakerId,
          settingsRef.current.ttsLengthScale
        );
        setBrowserTtsStatus("ready");

        if (activeTurnIdRef.current !== turnId) {
          URL.revokeObjectURL(res.wavBlobUrl);
          return;
        }

        audioObjectUrlsRef.current.push(res.wavBlobUrl);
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

        ttsRef.current.enqueueWaveform(res.waveform, res.sampleRate, res.wavBlobUrl);
        await ttsRef.current.waitForQueueIdle();

        if (settingsRef.current.lowMemoryMode) {
          await ttsRef.current.unload();
          setBrowserTtsStatus("idle");
        }
      } catch (err) {
        console.warn("Browser TTS ONNX failed, falling back to local backend ONNX:", err);
        setBrowserTtsStatus("error");
        try {
          const backRes = await synthesizeTtsBackend(
            text,
            undefined,
            settingsRef.current.ttsLengthScale,
            settingsRef.current.ttsSpeakerId,
            settingsRef.current.ttsEmotionId
          );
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
          ttsRef.current.enqueueWavBuffer(backRes.arrayBuffer, wavBlobUrl);
          await ttsRef.current.waitForQueueIdle();
        } catch (fallbackErr) {
          setErrorBanner(
            `Ninada v5.1.2 TTS synthesis failed: ${fallbackErr instanceof Error ? fallbackErr.message : String(fallbackErr)}`
          );
        }
      } finally {
        finishSpeakingTurn(turnId);
      }
    },
    [finishSpeakingTurn]
  );

  // Initialize full-duplex Binary WebSocket connection & periodic model status
  useEffect(() => {
    const client = new VoiceWebSocketClient();
    wsClientRef.current = client;
    ttsRef.current = new MmsTamilBrowserTts("/models/pocket-tts-tamil-onnx-int4");

    ttsRef.current.setPlaybackGain(settingsRef.current.ttsVolumeBoost);
    // Keep Web Audio playbackRate at 1.0 in backend-onnx mode so Ninada ONNX length_scale controls speed cleanly
    ttsRef.current.setPlaybackRate(
      settingsRef.current.ttsExecutionMode === "browser-onnx"
        ? 1.0 / settingsRef.current.ttsLengthScale
        : 1.0
    );

    const unsubStatus = client.onStatus((snap) => {
      setWsStatus(snap);
      if (snap.connected) {
        setErrorBanner((prev) =>
          prev?.includes("WebSocket") ? null : prev
        );
      } else if (snap.phase === "failed") {
        setErrorBanner(
          (prev) => prev || "WebSocket connection lost with local assistant backend. Reconnecting..."
        );
      }
    });

    const unsubAudioChunk = client.onAudioChunk((chunk) => {
      if (!activeTurnIdRef.current) return;
      if (!settingsRef.current.voicePlaybackEnabled) return;
      if (settingsRef.current.ttsExecutionMode !== "backend-onnx") return;
      stateRef.current = "SPEAKING";
      setState("SPEAKING");
      vadRef.current?.setBargeInMode(true);
      // Sample-exact 0.000ms gapless Web Audio scheduling for real-time streamed 24 kHz Ninada frames
      ttsRef.current?.enqueueWaveform(chunk.pcm, chunk.sampleRate);
    });

    const unsubEvent = client.onEvent((ev: WsIncomingEvent) => {
      if (ev.type === "standby_state") {
        inStandbyRef.current = Boolean(ev.in_standby);
        if (ev.in_standby) {
          clearSilenceTimer();
          if (micRef.current && stateRef.current !== "SPEAKING") {
            stateRef.current = "STANDBY";
            setState("STANDBY");
          }
        } else {
          hasIntroducedRef.current = true;
          silencePromptCountRef.current = 0;
        }
        return;
      }

      if (ev.type === "standby_ignored") {
        if (ev.turn_id && ev.turn_id === activeTurnIdRef.current) {
          activeTurnIdRef.current = null;
        }
        inStandbyRef.current = true;
        if (micRef.current) {
          stateRef.current = "STANDBY";
          setState("STANDBY");
        }
        return;
      }

      if (ev.type === "state") {
        if (ev.turn_id && ev.turn_id !== activeTurnIdRef.current) return;
        const st = ev.state as ConversationState;
        if (st === "STANDBY") {
          inStandbyRef.current = true;
          stateRef.current = micRef.current ? "STANDBY" : "IDLE";
          setState(stateRef.current);
        } else if (st === "IDLE" && micRef.current) {
          stateRef.current = inStandbyRef.current ? "STANDBY" : "LISTENING";
          setState(stateRef.current);
        } else {
          stateRef.current = st;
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

      if (ev.type === "system_tool_result") {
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
                text: "",
                timestamp: Date.now(),
                streaming: true,
                systemMetrics: ev.result,
              },
            ];
          }
          return prev.map((m) => (m.id === msgId ? { ...m, systemMetrics: ev.result } : m));
        });
        return;
      }

      if (ev.type === "command_approval_request") {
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
                text: "",
                timestamp: Date.now(),
                streaming: true,
                commandApproval: ev.approval,
              },
            ];
          }
          return prev.map((m) => (m.id === msgId ? { ...m, commandApproval: ev.approval } : m));
        });
        return;
      }

      if (ev.type === "command_approval_resolved") {
        const targetApprovalId = ev.approval?.approval_id;
        if (targetApprovalId) {
          setMessages((prev) =>
            prev.map((m) =>
              m.commandApproval?.approval_id === targetApprovalId
                ? { ...m, commandApproval: { ...m.commandApproval, ...ev.approval } }
                : m
            )
          );
        }
        return;
      }

      if (ev.type === "system_command_result") {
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
                text: "",
                timestamp: Date.now(),
                streaming: true,
                commandResult: ev.result,
              },
            ];
          }
          return prev.map((m) => (m.id === msgId ? { ...m, commandResult: ev.result } : m));
        });
        return;
      }

      if (ev.type === "n8n_tool_result") {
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
                text: "",
                timestamp: Date.now(),
                streaming: true,
                n8nResult: ev.result,
              },
            ];
          }
          return prev.map((m) => (m.id === msgId ? { ...m, n8nResult: ev.result } : m));
        });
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

        // Stream 2–3 word phrases immediately in optional browser-onnx mode too
        if (
          settingsRef.current.voicePlaybackEnabled &&
          settingsRef.current.ttsExecutionMode === "browser-onnx" &&
          !settingsRef.current.lowMemoryMode
        ) {
          browserStreamBufRef.current += ev.token;
          const { ready, remaining } = extractReadyStreamingPhrases(
            browserStreamBufRef.current,
            browserStreamFirstPendingRef.current
          );
          browserStreamBufRef.current = remaining;
          for (const phrase of ready) {
            browserStreamFirstPendingRef.current = false;
            enqueueBrowserStreamPhrase(ev.turn_id, phrase);
          }
        }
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
                clarification: Boolean(ev.clarification),
              },
            ];
          }
          return prev.map((m) =>
            m.id === msgId
              ? {
                  ...m,
                  text: ev.text,
                  metrics: baseMetrics,
                  streaming: false,
                  clarification: Boolean(ev.clarification),
                }
              : m
          );
        });

        if (
          settingsRef.current.voicePlaybackEnabled &&
          settingsRef.current.ttsExecutionMode === "browser-onnx"
        ) {
          if (!settingsRef.current.lowMemoryMode) {
            void finalizeBrowserStreamTurn(ev.turn_id, ev.text, baseMetrics);
          } else {
            void speakBrowserTts(ev.turn_id, ev.text, baseMetrics);
          }
        } else if (!settingsRef.current.voicePlaybackEnabled) {
          const totalMs = Number((performance.now() - turnStartPerfRef.current).toFixed(2));
          setLastMetrics({ ...baseMetrics, endToEndMs: totalMs });
        }
        return;
      }

      if (ev.type === "tts_stream_chunk") {
        if (ev.turn_id !== activeTurnIdRef.current) return;
        stateRef.current = "SPEAKING";
        setState("SPEAKING");
        return;
      }

      if (ev.type === "turn_complete") {
        if (ev.turn_id !== activeTurnIdRef.current) return;

        if (ev.is_greeting) {
          hasIntroducedRef.current = true;
        }
        if (typeof ev.in_standby === "boolean") {
          inStandbyRef.current = ev.in_standby;
        }

        // If this turn completes the booking/reschedule/cancel/revoke or goodbye,
        // mute the microphone immediately while letting the final spoken audio finish cleanly!
        if (ev.end_session) {
          pendingEndSessionTurnRef.current = ev.turn_id;
          muteMicrophoneOnly();
        }

        if (ev.audio_via_ws) {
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
                ? {
                    ...m,
                    audioUrl: ev.replay_url ?? m.audioUrl,
                    metrics: finalMetrics,
                    streaming: false,
                  }
                : m
            )
          );

          // Exact client-side playback completion for lossless binary WebSocket audio frames
          void ttsRef.current?.waitForQueueIdle().finally(() => {
            finishSpeakingTurn(ev.turn_id);
          });
          return;
        }

        if (
          !settingsRef.current.voicePlaybackEnabled ||
          settingsRef.current.ttsExecutionMode !== "browser-onnx"
        ) {
          finishSpeakingTurn(ev.turn_id);
        }
        return;
      }

      if (ev.type === "error") {
        setErrorBanner(ev.message);
        if (ev.turn_id === activeTurnIdRef.current) {
          activeTurnIdRef.current = null;
          waitingDrainTurnRef.current = null;
          clearDrainTimer();
        }
        const nextState: ConversationState = micRef.current ? "LISTENING" : "ERROR";
        stateRef.current = nextState;
        setState(nextState);
      }
    });

    client.connect();
    void refreshHealthTitle();
    void refreshModels();
    const interval = window.setInterval(() => void refreshModels(), 15000);

    return () => {
      window.clearInterval(interval);
      if (endSessionTimerRef.current !== null) {
        window.clearTimeout(endSessionTimerRef.current);
        endSessionTimerRef.current = null;
      }
      clearDrainTimer();
      clearSilenceTimer();
      unsubStatus();
      unsubAudioChunk();
      unsubEvent();
      client.disconnect();
      micRef.current?.stop();
      void vadRef.current?.dispose();
      void ttsRef.current?.unload();
      audioObjectUrlsRef.current.forEach((u) => URL.revokeObjectURL(u));
    };
  }, [clearDrainTimer, enqueueBrowserStreamPhrase, finalizeBrowserStreamTurn, finishSpeakingTurn, muteMicrophoneOnly, refreshHealthTitle, refreshModels, speakBrowserTts]);

  const buildHistoryPayload = () =>
    messagesRef.current
      .filter((m) => m.text.trim().length > 0 && !m.streaming && !m.clarification)
      .slice(-16)
      .map((m) => ({ role: m.role, content: m.text }));

  const buildTurnSettingsPayload = () => ({
    tts_mode: settingsRef.current.ttsExecutionMode,
    voice_playback: settingsRef.current.voicePlaybackEnabled,
    low_memory_mode: settingsRef.current.lowMemoryMode,
  });

  const handleVadSpeechSegment = useCallback(
    async (segment: VadSegmentEvent) => {
      if (stateRef.current === "SPEAKING" || stateRef.current === "GENERATING_RESPONSE") {
        ttsRef.current?.stopPlayback();
        wsClientRef.current?.sendCancel();
      }

      if (!wsClientRef.current?.isConnected) {
        setErrorBanner("WebSocket connection is not active yet. Please wait a moment and try again.");
        return;
      }

      setErrorBanner(null);
      clearDrainTimer();
      clearSilenceTimer();
      silencePromptCountRef.current = 0;
      waitingDrainTurnRef.current = null;
      resetBrowserStreamState();
      turnChunkBuffersRef.current = [];
      turnChunkTempUrlsRef.current.splice(0).forEach((u) => URL.revokeObjectURL(u));

      const turnId = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      activeTurnIdRef.current = turnId;
      turnStartPerfRef.current = performance.now();
      turnVadMsRef.current = segment.avgVadInferenceMs;
      // Keep HUD calmly in STANDBY while backend checks whether speech contains the wake word
      if (!inStandbyRef.current) {
        stateRef.current = "PROCESSING_SPEECH";
        setState("PROCESSING_SPEECH");
      }

      const history = buildHistoryPayload();
      const turnSettings = buildTurnSettingsPayload();

      // Primary path: microphone audio already streamed live as raw int16 binary WebSocket frames!
      if (wsClientRef.current.hasMicTrack) {
        wsClientRef.current.sendSpeechEnd(turnId, history, turnSettings);
        return;
      }

      // Fallback path: send WAV payload over WebSocket if binary mic streaming wasn't active
      const wavBlob = encodeWavFromFloat32(segment.audio16k, 16000);
      const audioBase64 = await blobToBase64(wavBlob);
      wsClientRef.current.sendAudioUtteranceChunked(turnId, audioBase64, history, turnSettings);
    },
    [clearDrainTimer, resetBrowserStreamState]
  );

  const startListening = useCallback(async () => {
    setErrorBanner(null);
    clearSilenceTimer();
    silencePromptCountRef.current = 0;
    const healthPromise = refreshHealthTitle();
    if (endSessionTimerRef.current !== null) {
      window.clearTimeout(endSessionTimerRef.current);
      endSessionTimerRef.current = null;
    }
    pendingEndSessionTurnRef.current = null;

    // Unlock Web Audio synchronously inside user tap/click gesture
    ttsRef.current?.unlockAudio();

    if (stateRef.current === "SPEAKING" || stateRef.current === "GENERATING_RESPONSE") {
      ttsRef.current?.stopPlayback();
      wsClientRef.current?.sendCancel();
      activeTurnIdRef.current = null;
      waitingDrainTurnRef.current = null;
      clearDrainTimer();
    }

    // Keep existing conversation messages when resuming mic (so AI does not re-introduce itself);
    // only clear when explicitly starting a fresh conversation after a call ended or Clear was clicked.
    inStandbyRef.current = false;
    setCallEnded(false);
    if (!hasIntroducedRef.current) {
      audioObjectUrlsRef.current.forEach((u) => URL.revokeObjectURL(u));
      audioObjectUrlsRef.current = [];
      setMessages([]);
    }

    let mic: MicrophoneCapture | null = null;
    try {
      // 1. Acquire microphone FIRST synchronously within user click gesture
      mic = new MicrophoneCapture({
        targetSampleRate: 16000,
        frameSize: 512,
        highPassFilterEnabled: settingsRef.current.highPassFilterEnabled,
        noiseGateEnabled: settingsRef.current.noiseGateEnabled,
        onFrame: (frame) => {
          // Stream live 16 kHz mic PCM continuously as binary WebSocket frames
          wsClientRef.current?.sendMicPcmFrame(frame);
          // Keep Silero VAD active during LISTENING, STANDBY (wake-word), SPEAKING & GENERATING_RESPONSE (barge-in)!
          const cur = stateRef.current;
          if (cur !== "LISTENING" && cur !== "STANDBY" && cur !== "SPEAKING" && cur !== "GENERATING_RESPONSE") return;
          if ((cur === "LISTENING" || cur === "STANDBY") && Date.now() < vadResumeAfterRef.current) return;
          if (!vadRef.current?.isLoaded) return;
          vadRef.current.setBargeInMode(cur === "SPEAKING" || cur === "GENERATING_RESPONSE");
          vadRef.current.pushFrame(frame);
        },
        onError: (err) => {
          setErrorBanner(err.message);
          setState("ERROR");
        },
      });

      await mic.start();
      micRef.current = mic;
      wsClientRef.current?.setMicStreamingActive(true);
      setIsMicActive(true);
      stateRef.current = "LISTENING";
      setState("LISTENING");

      // 2. Ensure a fresh full-duplex Binary WebSocket session is connected AND latest .env config is loaded
      const [connected] = await Promise.all([
        wsClientRef.current ? wsClientRef.current.waitUntilConnected(5000) : Promise.resolve(false),
        healthPromise,
      ]);
      if (!micRef.current) return;

      // 3. Initialize Silero VAD ONNX Runtime Web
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
              clearSilenceTimer();
              silencePromptCountRef.current = 0;
              // Natural mid-speech barge-in: immediately interrupt AI playback & generation when user speaks!
              if (stateRef.current === "SPEAKING" || stateRef.current === "GENERATING_RESPONSE") {
                activeTurnIdRef.current = null;
                waitingDrainTurnRef.current = null;
                clearDrainTimer();
                resetBrowserStreamState();
                ttsRef.current?.stopPlayback();
                wsClientRef.current?.sendCancel();
                setMessages((prev) => prev.map((m) => (m.streaming ? { ...m, streaming: false } : m)));
                vadRef.current?.setBargeInMode(false);
                stateRef.current = "LISTENING";
                setState("LISTENING");
                // Include extra pre-roll (~550ms) so the opening syllables of the interruption are captured
                wsClientRef.current?.sendSpeechStart(550);
              } else {
                wsClientRef.current?.sendSpeechStart(350);
              }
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

      // 4. Introduce ONCE on the very first conversation start — never repeat introductions!
      if (connected && micRef.current && wsClientRef.current?.isConnected) {
        if (!hasIntroducedRef.current) {
          const greetTurnId = `greet-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
          activeTurnIdRef.current = greetTurnId;
          turnStartPerfRef.current = performance.now();
          turnVadMsRef.current = undefined;
          stateRef.current = "SPEAKING";
          setState("SPEAKING");
          wsClientRef.current.sendStartGreeting(greetTurnId, buildTurnSettingsPayload(), false);
        } else {
          stateRef.current = "LISTENING";
          setState("LISTENING");
          scheduleSilenceTimer();
        }
      }
    } catch (err) {
      if (mic) {
        wsClientRef.current?.setMicStreamingActive(false);
        mic.stop();
        if (micRef.current === mic) micRef.current = null;
      }
      const msg = err instanceof Error ? err.message : String(err);
      setErrorBanner(msg);
      setIsMicActive(false);
      stateRef.current = "ERROR";
      setState("ERROR");
    }
  }, [clearDrainTimer, handleVadSpeechSegment, resetBrowserStreamState]);

  const stopListening = useCallback(async () => {
    if (endSessionTimerRef.current !== null) {
      window.clearTimeout(endSessionTimerRef.current);
      endSessionTimerRef.current = null;
    }
    pendingEndSessionTurnRef.current = null;
    activeTurnIdRef.current = null;
    waitingDrainTurnRef.current = null;
    clearDrainTimer();
    ttsRef.current?.stopPlayback();
    wsClientRef.current?.sendCancel();
    muteMicrophoneOnly();
    // Hang up current WebSocket session cleanly so the next mic tap opens a brand-new phone call session
    wsClientRef.current?.disconnect();
    setCallEnded(true);
    stateRef.current = "IDLE";
    setState("IDLE");
  }, [clearDrainTimer, muteMicrophoneOnly]);

  const sendTextMessage = useCallback(
    (text: string) => {
      const trimmed = text.trim();
      if (!trimmed) return;
      // Unlock Web Audio inside the user's click/Enter gesture
      ttsRef.current?.unlockAudio();
      if (!wsClientRef.current?.isConnected) {
        setErrorBanner("Not connected to local assistant over WebSocket.");
        return;
      }

      setErrorBanner(null);
      clearDrainTimer();
      clearSilenceTimer();
      silencePromptCountRef.current = 0;
      waitingDrainTurnRef.current = null;
      resetBrowserStreamState();
      ttsRef.current?.stopPlayback();
      wsClientRef.current.sendCancel();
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
      stateRef.current = "GENERATING_RESPONSE";
      setState("GENERATING_RESPONSE");

      wsClientRef.current.send({
        type: "text_message",
        turn_id: turnId,
        text: trimmed,
        history: buildHistoryPayload(),
        settings: buildTurnSettingsPayload(),
      });
    },
    [clearDrainTimer, resetBrowserStreamState]
  );

  const respondToCommandApproval = useCallback(
    async (approvalId: string, decision: "approve" | "reject") => {
      if (!approvalId) return;
      setErrorBanner(null);
      if (!wsClientRef.current) return;
      if (!wsClientRef.current.isConnected) {
        const connected = await wsClientRef.current.waitUntilConnected(5000);
        if (!connected) {
          setErrorBanner("WebSocket connection is not ready yet.");
          return;
        }
      }
      clearDrainTimer();
      clearSilenceTimer();
      resetBrowserStreamState();
      ttsRef.current?.stopPlayback();

      const turnId = `cmd-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      activeTurnIdRef.current = turnId;
      turnStartPerfRef.current = performance.now();
      turnVadMsRef.current = undefined;

      setMessages((prev) => [
        ...prev,
        {
          id: `user-${turnId}`,
          role: "user",
          text: decision === "approve" ? "Approved command execution" : "Cancelled command execution",
          timestamp: Date.now(),
        },
      ]);
      stateRef.current = "GENERATING_RESPONSE";
      setState("GENERATING_RESPONSE");

      wsClientRef.current.sendCommandApproval(
        turnId,
        approvalId,
        decision,
        buildTurnSettingsPayload()
      );
    },
    [clearDrainTimer, clearSilenceTimer, resetBrowserStreamState]
  );

  const clearConversation = useCallback(() => {
    stopSpeakingAndCancel();
    hasIntroducedRef.current = false;
    inStandbyRef.current = false;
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
    aiTitle,
    callEnded,
    state,
    messages,
    settings,
    modelsStatus,
    wsConnected: wsStatus.connected,
    wsStatus,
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
    respondToCommandApproval,
    clearConversation,
    refreshModels,
    triggerLoadModel,
    triggerUnloadAll,
  };
}
