/**
 * Full-duplex Binary WebSocket voice & event client for Tamil Voice AI.
 *
 * Connects directly to `/ws/conversation` (zero WebRTC / SDP / ICE / UDP overhead):
 *   - Client -> Server binary frames : raw 16 kHz mono int16 LE microphone PCM frames
 *   - Server -> Client binary frames : 12-byte LE header (seq, sampleRate, isFinal) + 24 kHz mono int16 PCM TTS
 *   - Bidirectional text frames      : JSON control, transcripts, streaming LLM deltas, tool status & metrics
 */

import type {
  CommandApprovalPayload,
  CommandExecutionResultPayload,
  N8nToolResultPayload,
  SystemToolResultPayload,
} from "../types/conversation";

export type WsConnectionPhase =
  | "disconnected"
  | "connecting"
  | "connected"
  | "failed";

export interface WsStatusSnapshot {
  connected: boolean;
  phase: WsConnectionPhase;
  sessionId: string | null;
  hasRemoteAudio: boolean;
  hasMicTrack: boolean;
}

export type WsIncomingEvent =
  | { type: "ws_ready"; session_id: string; input_sample_rate: number; audio_sample_rate: number; transport?: string }
  | { type: "pong"; ts: number; session_id?: string }
  | { type: "state"; turn_id?: string; state: string }
  | { type: "transcript"; turn_id: string; text: string; stt_recognition_ms: number; audio_duration_s: number }
  | { type: "llm_delta"; turn_id: string; token: string; first_token_ms: number }
  | { type: "llm_done"; turn_id: string; text: string; is_greeting?: boolean; clarification?: boolean; in_standby?: boolean; metrics: Record<string, number> }
  | { type: "standby_state"; turn_id?: string; in_standby: boolean; woke_up?: boolean; matched_phrase?: string; reason?: string }
  | { type: "standby_ignored"; turn_id?: string; in_standby: boolean; reason?: string }
  | { type: "memory_recalled"; turn_id?: string; retrieval: Record<string, unknown> }
  | {
      type: "tts_stream_chunk";
      turn_id: string;
      seq: number;
      sample_rate: number;
      duration_s: number;
      tts_generation_ms: number;
      via_binary_ws?: boolean;
    }
  | {
      type: "turn_complete";
      turn_id: string;
      is_greeting?: boolean;
      skipped_intro?: boolean;
      in_standby?: boolean;
      ignored?: boolean;
      end_session?: boolean;
      tts_chunks_sent?: number;
      audio_via_ws?: boolean;
      audio_via_binary_ws?: boolean;
      replay_url?: string | null;
      clarification?: boolean;
      metrics: Record<string, number>;
    }
  | { type: "system_tool_result"; turn_id: string; result: SystemToolResultPayload }
  | { type: "command_approval_request"; turn_id: string; approval: CommandApprovalPayload }
  | { type: "command_approval_resolved"; turn_id: string; approval: CommandApprovalPayload }
  | { type: "system_command_result"; turn_id: string; result: CommandExecutionResultPayload }
  | { type: "n8n_tool_result"; turn_id: string; result: N8nToolResultPayload }
  | { type: "cancelled"; turn_id?: string }
  | { type: "error"; turn_id?: string; code?: string; message: string };

export interface WsBinaryAudioChunk {
  seq: number;
  sampleRate: number;
  pcm: Float32Array;
}

const WS_TEXT_CHUNK_SIZE = 48000;

export class VoiceWebSocketClient {
  private ws: WebSocket | null = null;
  private pendingBinaryAudio = new Map<number, Uint8Array[]>();
  private sessionId: string | null = null;
  private phase: WsConnectionPhase = "disconnected";
  private reconnectTimer: number | null = null;
  private closedByUser = false;
  private micStreamingActive = false;

  private eventListeners = new Set<(ev: WsIncomingEvent) => void>();
  private audioChunkListeners = new Set<(chunk: WsBinaryAudioChunk) => void>();
  private statusListeners = new Set<(snap: WsStatusSnapshot) => void>();

  public get isConnected(): boolean {
    return this.ws !== null && this.ws.readyState === WebSocket.OPEN;
  }

  public get hasMicTrack(): boolean {
    return this.micStreamingActive && this.isConnected;
  }

  public get currentSessionId(): string | null {
    return this.sessionId;
  }

  public getSnapshot(): WsStatusSnapshot {
    const open = this.isConnected;
    return {
      connected: open,
      phase: this.phase,
      sessionId: this.sessionId,
      hasRemoteAudio: open,
      hasMicTrack: this.hasMicTrack,
    };
  }

  private emitStatus(): void {
    const snap = this.getSnapshot();
    this.statusListeners.forEach((fn) => fn(snap));
  }

  public setMicStreamingActive(active: boolean): void {
    this.micStreamingActive = active;
    this.emitStatus();
  }

  /** Stream a live 16 kHz mono float32 mic frame (512 samples = 32 ms) as raw int16 binary WebSocket frame. */
  public sendMicPcmFrame(frame16k: Float32Array): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    // Backpressure guard so TCP send buffer never bloats if link stalls
    if (this.ws.bufferedAmount > 65536) return;
    const pcm16 = new Int16Array(frame16k.length);
    for (let i = 0; i < frame16k.length; i++) {
      const s = Math.max(-1, Math.min(1, frame16k[i]));
      pcm16[i] = s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff);
    }
    try {
      this.ws.send(pcm16.buffer);
    } catch {
      // ignore transient send errors during disconnect
    }
  }

  public connect(): void {
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    this.closedByUser = false;
    this.clearReconnectTimer();
    this.openSocket();
  }

  private clearReconnectTimer(): void {
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private scheduleReconnect(delayMs = 1500): void {
    if (this.closedByUser || this.reconnectTimer !== null) return;
    this.reconnectTimer = window.setTimeout(() => {
      this.reconnectTimer = null;
      if (!this.closedByUser && !this.isConnected) {
        this.openSocket();
      }
    }, delayMs);
  }

  private openSocket(): void {
    this.teardownSocketOnly();
    this.phase = "connecting";
    this.emitStatus();

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${window.location.host}/ws/conversation`;

    let ws: WebSocket;
    try {
      ws = new WebSocket(url);
    } catch {
      this.phase = "failed";
      this.emitStatus();
      this.scheduleReconnect(2000);
      return;
    }

    ws.binaryType = "arraybuffer";
    this.ws = ws;

    ws.onopen = () => {
      if (this.ws !== ws) return;
      this.phase = "connected";
      this.emitStatus();
    };

    ws.onmessage = (evt) => {
      if (this.ws !== ws) return;
      if (evt.data instanceof ArrayBuffer) {
        this.handleBinaryAudioFrame(evt.data);
        return;
      }
      if (typeof evt.data !== "string") return;
      try {
        const parsed = JSON.parse(evt.data) as WsIncomingEvent;
        if (parsed.type === "ws_ready" && parsed.session_id) {
          this.sessionId = parsed.session_id;
          this.emitStatus();
        }
        this.eventListeners.forEach((fn) => fn(parsed));
      } catch {
        // ignore malformed JSON
      }
    };

    ws.onerror = () => {
      if (this.ws !== ws) return;
      if (!this.closedByUser) {
        this.phase = "failed";
        this.emitStatus();
      }
    };

    ws.onclose = () => {
      if (this.ws !== ws) return;
      this.ws = null;
      this.sessionId = null;
      this.pendingBinaryAudio.clear();
      if (!this.closedByUser) {
        this.phase = "disconnected";
        this.emitStatus();
        this.scheduleReconnect(1500);
      } else {
        this.phase = "disconnected";
        this.emitStatus();
      }
    };
  }

  private handleBinaryAudioFrame(buf: ArrayBuffer): void {
    if (buf.byteLength <= 12) return;
    const view = new DataView(buf);
    const seq = view.getUint32(0, true);
    const sampleRate = view.getUint32(4, true) || 24000;
    const isFinal = view.getUint32(8, true) === 1;
    const payload = new Uint8Array(buf, 12);

    let parts = this.pendingBinaryAudio.get(seq);
    if (!parts) {
      parts = [];
      this.pendingBinaryAudio.set(seq, parts);
    }
    parts.push(payload);

    if (isFinal) {
      this.pendingBinaryAudio.delete(seq);
      let totalBytes = 0;
      for (const p of parts) totalBytes += p.byteLength;
      const merged = new Uint8Array(totalBytes);
      let off = 0;
      for (const p of parts) {
        merged.set(p, off);
        off += p.byteLength;
      }
      const sampleCount = Math.floor(totalBytes / 2);
      const pcm = new Float32Array(sampleCount);
      const pcmView = new DataView(merged.buffer, merged.byteOffset, sampleCount * 2);
      for (let i = 0; i < sampleCount; i++) {
        pcm[i] = pcmView.getInt16(i * 2, true) / 32768.0;
      }
      this.audioChunkListeners.forEach((fn) => fn({ seq, sampleRate, pcm }));
    }
  }

  private teardownSocketOnly(): void {
    this.pendingBinaryAudio.clear();
    if (this.ws) {
      const old = this.ws;
      this.ws = null;
      try {
        old.onopen = null;
        old.onmessage = null;
        old.onclose = null;
        old.onerror = null;
        old.close();
      } catch {
        // ignore
      }
    }
    this.sessionId = null;
  }

  public send(payload: Record<string, unknown>): boolean {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      return false;
    }
    try {
      this.ws.send(JSON.stringify(payload));
      return true;
    } catch {
      return false;
    }
  }

  public sendSpeechStart(prerollMs = 350): boolean {
    return this.send({ type: "speech_start", preroll_ms: prerollMs });
  }

  public sendSpeechEnd(
    turnId: string,
    history: Array<{ role: string; content: string }>,
    settings: Record<string, unknown>
  ): boolean {
    return this.send({
      type: "speech_end",
      turn_id: turnId,
      history,
      settings,
    });
  }

  public sendAudioUtteranceChunked(
    turnId: string,
    audioBase64: string,
    history: Array<{ role: string; content: string }>,
    settings: Record<string, unknown>
  ): boolean {
    if (!this.isConnected) return false;
    const total = audioBase64.length;
    if (total <= WS_TEXT_CHUNK_SIZE) {
      return this.send({
        type: "audio_utterance",
        turn_id: turnId,
        audio_base64: audioBase64,
        history,
        settings,
      });
    }
    for (let offset = 0; offset < total; offset += WS_TEXT_CHUNK_SIZE) {
      const isFinal = offset + WS_TEXT_CHUNK_SIZE >= total;
      const ok = this.send({
        type: "audio_chunk",
        turn_id: turnId,
        chunk: audioBase64.slice(offset, offset + WS_TEXT_CHUNK_SIZE),
        is_final: isFinal,
        ...(isFinal ? { history, settings } : {}),
      });
      if (!ok) return false;
    }
    return true;
  }

  public clearPendingAudio(): void {
    this.pendingBinaryAudio.clear();
  }

  public sendStartGreeting(
    turnId: string,
    settings: Record<string, unknown>,
    alreadyIntroduced = false
  ): boolean {
    return this.send({
      type: "start_greeting",
      turn_id: turnId,
      already_introduced: alreadyIntroduced,
      settings,
    });
  }

  public sendEnterStandby(): boolean {
    return this.send({ type: "enter_standby" });
  }

  public sendWakeUp(): boolean {
    return this.send({ type: "wake_up" });
  }

  public sendSilenceTimeout(
    turnId: string,
    silenceCount: number,
    waitSeconds: number,
    history: Array<{ role: string; content: string }>,
    settings: Record<string, unknown>
  ): boolean {
    return this.send({
      type: "user_silence_timeout",
      turn_id: turnId,
      silence_count: silenceCount,
      wait_seconds: waitSeconds,
      history,
      settings,
    });
  }

  public waitUntilConnected(timeoutMs = 5000): Promise<boolean> {
    if (this.isConnected) {
      return Promise.resolve(true);
    }
    this.connect();
    return new Promise<boolean>((resolve) => {
      const timer = window.setTimeout(() => {
        unsub();
        resolve(this.isConnected);
      }, timeoutMs);
      const unsub = this.onStatus((snap) => {
        if (snap.connected) {
          window.clearTimeout(timer);
          unsub();
          resolve(true);
        }
      });
    });
  }

  public sendCommandApproval(
    turnId: string,
    approvalId: string,
    decision: "approve" | "reject",
    settings: Record<string, unknown>
  ): boolean {
    return this.send({
      type: "command_approval",
      turn_id: turnId,
      approval_id: approvalId,
      decision,
      settings,
    });
  }

  public sendCancel(): void {
    this.pendingBinaryAudio.clear();
    this.send({ type: "cancel" });
  }

  public disconnect(): void {
    this.closedByUser = true;
    this.clearReconnectTimer();
    this.teardownSocketOnly();
    this.phase = "disconnected";
    this.emitStatus();
  }

  public onEvent(listener: (ev: WsIncomingEvent) => void): () => void {
    this.eventListeners.add(listener);
    return () => this.eventListeners.delete(listener);
  }

  public onAudioChunk(listener: (chunk: WsBinaryAudioChunk) => void): () => void {
    this.audioChunkListeners.add(listener);
    return () => this.audioChunkListeners.delete(listener);
  }

  public onStatus(listener: (snap: WsStatusSnapshot) => void): () => void {
    this.statusListeners.add(listener);
    listener(this.getSnapshot());
    return () => this.statusListeners.delete(listener);
  }
}
