/**
 * Real-time WebRTC DataChannel voice & event client for Tamil Voice AI.
 *
 * - Negotiates SDP Offer/Answer + Trickle ICE via the local WebRTC Signaling Server
 *   (/ws/webrtc/signal with automatic HTTP /api/webrtc/offer fallback).
 * - Uses three ordered WebRTC DTLS/SCTP DataChannels instead of a browser m=audio track:
 *     1. "events" : transcripts, streaming LLM deltas, VAD speech markers, metrics, cancel
 *     2. "audio"  : lossless 24 kHz PCM16 assistant TTS chunks (played via full-volume Media
 *                   HTMLAudioElement — identical volume & quality to Replay, with ZERO OS
 *                   WebRTC communications/voice-call 80% ducking!)
 *     3. "mic"    : live 16 kHz mono PCM16 microphone audio frames for zero-upload STT
 */

export type WebRtcConnectionPhase =
  | "disconnected"
  | "signaling"
  | "connecting"
  | "connected"
  | "failed";

export interface WebRtcStatusSnapshot {
  connected: boolean;
  phase: WebRtcConnectionPhase;
  peerId: string | null;
  iceState: RTCIceConnectionState | "new";
  dataChannelState: RTCDataChannelState | "closed";
  hasRemoteAudio: boolean;
  hasMicTrack: boolean;
}

export type WebRtcIncomingEvent =
  | { type: "webrtc_ready"; peer_id: string; audio_sample_rate: number }
  | { type: "pong"; ts: number; peer_id?: string }
  | { type: "state"; turn_id?: string; state: string }
  | { type: "transcript"; turn_id: string; text: string; stt_recognition_ms: number; audio_duration_s: number }
  | { type: "llm_delta"; turn_id: string; token: string; first_token_ms: number }
  | { type: "llm_done"; turn_id: string; text: string; is_greeting?: boolean; clarification?: boolean; metrics: Record<string, number> }
  | {
      type: "tts_stream_chunk";
      turn_id: string;
      seq: number;
      sample_rate: number;
      duration_s: number;
      tts_generation_ms: number;
      via_binary_dc?: boolean;
    }
  | { type: "audio_drain"; turn_id: string }
  | {
      type: "turn_complete";
      turn_id: string;
      is_greeting?: boolean;
      end_session?: boolean;
      tts_chunks_sent?: number;
      audio_via_webrtc?: boolean;
      audio_via_binary_dc?: boolean;
      replay_url?: string | null;
      clarification?: boolean;
      metrics: Record<string, number>;
    }
  | { type: "cancelled"; turn_id?: string }
  | { type: "error"; turn_id?: string; code?: string; message: string };

export interface WebRtcBinaryAudioChunk {
  seq: number;
  sampleRate: number;
  pcm: Float32Array;
}

interface IceConfigPayload {
  iceServers?: RTCIceServer[];
}

const DATA_CHANNEL_CHUNK_SIZE = 12000;

export class WebRTCVoiceClient {
  private pc: RTCPeerConnection | null = null;
  private dc: RTCDataChannel | null = null;
  private audioDc: RTCDataChannel | null = null;
  private micDc: RTCDataChannel | null = null;
  private pendingBinaryAudio = new Map<number, Uint8Array[]>();
  private signalWs: WebSocket | null = null;

  private peerId: string | null = null;
  private phase: WebRtcConnectionPhase = "disconnected";
  private pendingIceCandidates: RTCIceCandidateInit[] = [];
  private reconnectTimer: number | null = null;
  private closedByUser = false;
  private connecting = false;
  private micStreamingActive = false;

  private eventListeners = new Set<(ev: WebRtcIncomingEvent) => void>();
  private audioChunkListeners = new Set<(chunk: WebRtcBinaryAudioChunk) => void>();
  private statusListeners = new Set<(snap: WebRtcStatusSnapshot) => void>();

  public get isConnected(): boolean {
    return (
      this.dc !== null &&
      this.dc.readyState === "open" &&
      this.pc !== null &&
      (this.pc.connectionState === "connected" ||
        this.pc.iceConnectionState === "connected" ||
        this.pc.iceConnectionState === "completed")
    );
  }

  public get hasMicChannel(): boolean {
    return this.micDc !== null && this.micDc.readyState === "open";
  }

  public get hasMicTrack(): boolean {
    return this.micStreamingActive && this.hasMicChannel;
  }

  public get currentPeerId(): string | null {
    return this.peerId;
  }

  public getSnapshot(): WebRtcStatusSnapshot {
    return {
      connected: this.isConnected,
      phase: this.phase,
      peerId: this.peerId,
      iceState: this.pc?.iceConnectionState ?? "new",
      dataChannelState: this.dc?.readyState ?? "closed",
      hasRemoteAudio: this.audioDc !== null && this.audioDc.readyState === "open",
      hasMicTrack: this.hasMicTrack,
    };
  }

  private emitStatus(): void {
    const snap = this.getSnapshot();
    this.statusListeners.forEach((fn) => fn(snap));
  }

  /** No-op compatibility hooks (audio playback now uses full-volume Media HTMLAudioElement via ttsEngine). */
  public unlockRemoteAudio(): void {}
  public setRemoteAudioMuted(_muted: boolean): void {}
  public setPlaybackGain(_gain: number): void {}

  public setMicStreamingActive(active: boolean): void {
    this.micStreamingActive = active;
    this.emitStatus();
  }

  /** Stream a live 16 kHz mono float32 mic frame (512 samples = 32 ms) as raw int16 PCM over WebRTC "mic" channel. */
  public sendMicPcmFrame(frame16k: Float32Array): void {
    if (!this.micDc || this.micDc.readyState !== "open") return;
    // Backpressure guard so SCTP buffer never bloats if connection stalls
    if (this.micDc.bufferedAmount > 65536) return;
    const pcm16 = new Int16Array(frame16k.length);
    for (let i = 0; i < frame16k.length; i++) {
      const s = Math.max(-1, Math.min(1, frame16k[i]));
      pcm16[i] = s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff);
    }
    try {
      this.micDc.send(pcm16.buffer);
    } catch {
      // ignore transient send errors during disconnect
    }
  }

  public connect(): void {
    if (this.connecting || this.isConnected) return;
    this.closedByUser = false;
    this.clearReconnectTimer();
    void this.negotiate();
  }

  private clearReconnectTimer(): void {
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private scheduleReconnect(delayMs = 2000): void {
    if (this.closedByUser || this.reconnectTimer !== null) return;
    this.reconnectTimer = window.setTimeout(() => {
      this.reconnectTimer = null;
      if (!this.closedByUser && !this.isConnected) {
        void this.negotiate();
      }
    }, delayMs);
  }

  private teardownPeerOnly(): void {
    this.pendingIceCandidates = [];
    this.pendingBinaryAudio.clear();
    if (this.signalWs) {
      try {
        this.signalWs.onopen = null;
        this.signalWs.onmessage = null;
        this.signalWs.onclose = null;
        this.signalWs.onerror = null;
        this.signalWs.close();
      } catch {
        // ignore
      }
      this.signalWs = null;
    }
    for (const ch of [this.audioDc, this.micDc, this.dc]) {
      if (ch) {
        try {
          ch.onopen = null;
          ch.onmessage = null;
          ch.onclose = null;
          ch.onerror = null;
          ch.close();
        } catch {
          // ignore
        }
      }
    }
    this.audioDc = null;
    this.micDc = null;
    this.dc = null;
    if (this.pc) {
      try {
        this.pc.onicecandidate = null;
        this.pc.oniceconnectionstatechange = null;
        this.pc.onconnectionstatechange = null;
        this.pc.close();
      } catch {
        // ignore
      }
      this.pc = null;
    }
    this.peerId = null;
  }

  private async fetchIceConfig(): Promise<RTCIceServer[]> {
    try {
      const res = await fetch("/api/webrtc/ice-config");
      if (!res.ok) return [];
      const data = (await res.json()) as IceConfigPayload;
      return Array.isArray(data.iceServers) ? data.iceServers : [];
    } catch {
      return [];
    }
  }

  private async negotiate(): Promise<void> {
    if (this.connecting || this.closedByUser) return;
    this.connecting = true;
    this.teardownPeerOnly();
    this.phase = "signaling";
    this.emitStatus();

    try {
      const iceServers = await this.fetchIceConfig();
      if (this.closedByUser) return;

      const pc = new RTCPeerConnection({ iceServers });
      this.pc = pc;

      // 1. Ordered binary DataChannel ("audio") for lossless 24 kHz assistant TTS voice chunks
      const audioDc = pc.createDataChannel("audio", { ordered: true });
      audioDc.binaryType = "arraybuffer";
      this.audioDc = audioDc;
      audioDc.onopen = () => this.emitStatus();
      audioDc.onmessage = (evt) => {
        if (!(evt.data instanceof ArrayBuffer) || evt.data.byteLength <= 12) return;
        const view = new DataView(evt.data);
        const seq = view.getUint32(0, true);
        const sampleRate = view.getUint32(4, true) || 24000;
        const isFinal = view.getUint32(8, true) === 1;
        const payload = new Uint8Array(evt.data, 12);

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
      };

      // 2. Ordered binary DataChannel ("mic") for real-time 16 kHz microphone PCM frames
      const micDc = pc.createDataChannel("mic", { ordered: true });
      micDc.binaryType = "arraybuffer";
      this.micDc = micDc;
      micDc.onopen = () => this.emitStatus();

      // 3. Ordered JSON DataChannel ("events") for transcripts, streaming LLM deltas, and VAD triggers
      const dc = pc.createDataChannel("events", { ordered: true });
      this.dc = dc;

      dc.onopen = () => {
        this.phase = "connected";
        this.emitStatus();
      };

      dc.onmessage = (evt) => {
        if (typeof evt.data !== "string") return;
        try {
          const parsed = JSON.parse(evt.data) as WebRtcIncomingEvent;
          this.eventListeners.forEach((fn) => fn(parsed));
        } catch {
          // ignore malformed event
        }
      };

      dc.onclose = () => {
        if (!this.closedByUser && this.phase !== "signaling") {
          this.phase = "disconnected";
          this.emitStatus();
          this.scheduleReconnect(2000);
        }
      };

      pc.oniceconnectionstatechange = () => {
        const st = pc.iceConnectionState;
        if (st === "connected" || st === "completed") {
          if (this.dc?.readyState === "open") {
            this.phase = "connected";
          }
        } else if (st === "failed" || st === "closed") {
          this.phase = st === "failed" ? "failed" : "disconnected";
          this.scheduleReconnect(2000);
        }
        this.emitStatus();
      };

      pc.onconnectionstatechange = () => {
        const st = pc.connectionState;
        if (st === "connected") {
          if (this.dc?.readyState === "open") {
            this.phase = "connected";
          }
        } else if (st === "failed" || st === "disconnected" || st === "closed") {
          this.phase = st === "failed" ? "failed" : "disconnected";
          this.scheduleReconnect(2000);
        }
        this.emitStatus();
      };

      pc.onicecandidate = (evt) => {
        if (!evt.candidate) {
          this.sendTrickleCandidate({ candidate: "", sdpMid: null, sdpMLineIndex: null });
          return;
        }
        this.sendTrickleCandidate({
          candidate: evt.candidate.candidate,
          sdpMid: evt.candidate.sdpMid,
          sdpMLineIndex: evt.candidate.sdpMLineIndex,
        });
      };

      const wsSuccess = await this.negotiateViaSignalWebSocket(pc);
      if (!wsSuccess && !this.closedByUser) {
        await this.negotiateViaHttpOffer(pc);
      }

      if (!this.closedByUser) {
        this.phase = this.isConnected ? "connected" : "connecting";
        this.emitStatus();
      }
    } catch (err) {
      console.warn("WebRTC negotiation failed, retrying:", err);
      this.phase = "failed";
      this.emitStatus();
      this.scheduleReconnect(2500);
    } finally {
      this.connecting = false;
    }
  }

  private sendTrickleCandidate(cand: RTCIceCandidateInit): void {
    if (!this.peerId) {
      this.pendingIceCandidates.push(cand);
      return;
    }
    if (this.signalWs && this.signalWs.readyState === WebSocket.OPEN) {
      this.signalWs.send(
        JSON.stringify({
          type: "ice_candidate",
          peer_id: this.peerId,
          candidate: cand.candidate ?? "",
          sdpMid: cand.sdpMid ?? null,
          sdpMLineIndex: cand.sdpMLineIndex ?? null,
        })
      );
      return;
    }
    void fetch("/api/webrtc/ice-candidate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        peer_id: this.peerId,
        candidate: cand.candidate ?? "",
        sdpMid: cand.sdpMid ?? null,
        sdpMLineIndex: cand.sdpMLineIndex ?? null,
      }),
    }).catch(() => {});
  }

  private flushPendingCandidates(): void {
    const queued = this.pendingIceCandidates.splice(0);
    for (const cand of queued) {
      this.sendTrickleCandidate(cand);
    }
  }

  private negotiateViaSignalWebSocket(pc: RTCPeerConnection): Promise<boolean> {
    return new Promise((resolve) => {
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const url = `${proto}//${window.location.host}/ws/webrtc/signal`;
      let settled = false;
      const done = (ok: boolean) => {
        if (settled) return;
        settled = true;
        window.clearTimeout(timer);
        resolve(ok);
      };

      const timer = window.setTimeout(() => done(false), 6000);

      let ws: WebSocket;
      try {
        ws = new WebSocket(url);
      } catch {
        done(false);
        return;
      }
      this.signalWs = ws;

      ws.onopen = async () => {
        try {
          const offer = await pc.createOffer();
          await pc.setLocalDescription(offer);
          ws.send(
            JSON.stringify({
              type: "offer",
              sdp: pc.localDescription?.sdp ?? offer.sdp,
              sdp_type: "offer",
            })
          );
        } catch {
          done(false);
        }
      };

      ws.onmessage = async (evt) => {
        try {
          const msg = JSON.parse(evt.data as string) as Record<string, unknown>;
          if (msg.type === "answer" && typeof msg.sdp === "string") {
            this.peerId = typeof msg.peer_id === "string" ? msg.peer_id : null;
            await pc.setRemoteDescription({
              type: "answer",
              sdp: msg.sdp,
            });
            this.flushPendingCandidates();
            done(true);
          } else if (msg.type === "error") {
            done(false);
          }
        } catch {
          done(false);
        }
      };

      ws.onerror = () => done(false);
      ws.onclose = () => {
        if (!settled) done(false);
      };
    });
  }

  private async negotiateViaHttpOffer(pc: RTCPeerConnection): Promise<void> {
    if (!pc.localDescription) {
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
    }

    if (pc.iceGatheringState !== "complete") {
      await new Promise<void>((resolve) => {
        const timeout = window.setTimeout(resolve, 1500);
        const onChange = () => {
          if (pc.iceGatheringState === "complete") {
            window.clearTimeout(timeout);
            pc.removeEventListener("icegatheringstatechange", onChange);
            resolve();
          }
        };
        pc.addEventListener("icegatheringstatechange", onChange);
      });
    }

    const res = await fetch("/api/webrtc/offer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sdp: pc.localDescription?.sdp ?? "",
        type: "offer",
      }),
    });
    if (!res.ok) {
      throw new Error(`WebRTC HTTP signaling failed (HTTP ${res.status})`);
    }
    const ans = (await res.json()) as { peer_id: string; sdp: string; type: RTCSdpType };
    this.peerId = ans.peer_id;
    await pc.setRemoteDescription({ type: ans.type || "answer", sdp: ans.sdp });
    this.flushPendingCandidates();
  }

  public send(payload: Record<string, unknown>): boolean {
    if (!this.dc || this.dc.readyState !== "open") {
      return false;
    }
    try {
      this.dc.send(JSON.stringify(payload));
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
    if (!this.dc || this.dc.readyState !== "open") return false;
    const total = audioBase64.length;
    if (total <= DATA_CHANNEL_CHUNK_SIZE) {
      return this.send({
        type: "audio_utterance",
        turn_id: turnId,
        audio_base64: audioBase64,
        history,
        settings,
      });
    }
    for (let offset = 0; offset < total; offset += DATA_CHANNEL_CHUNK_SIZE) {
      const isFinal = offset + DATA_CHANNEL_CHUNK_SIZE >= total;
      const ok = this.send({
        type: "audio_chunk",
        turn_id: turnId,
        chunk: audioBase64.slice(offset, offset + DATA_CHANNEL_CHUNK_SIZE),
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
    settings: Record<string, unknown>
  ): boolean {
    return this.send({
      type: "start_greeting",
      turn_id: turnId,
      settings,
    });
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

  public waitUntilConnected(timeoutMs = 8000): Promise<boolean> {
    if (this.isConnected && this.audioDc !== null && this.audioDc.readyState === "open") {
      return Promise.resolve(true);
    }
    this.connect();
    return new Promise<boolean>((resolve) => {
      const timer = window.setTimeout(() => {
        unsub();
        resolve(this.isConnected);
      }, timeoutMs);
      const unsub = this.onStatus((snap) => {
        if (snap.connected && snap.hasRemoteAudio) {
          window.clearTimeout(timer);
          unsub();
          resolve(true);
        }
      });
    });
  }

  public sendCancel(): void {
    this.pendingBinaryAudio.clear();
    this.send({ type: "cancel" });
  }

  public disconnect(): void {
    this.closedByUser = true;
    this.clearReconnectTimer();
    const closingPeerId = this.peerId;
    if (this.signalWs && this.signalWs.readyState === WebSocket.OPEN) {
      try {
        this.signalWs.send(JSON.stringify({ type: "hangup" }));
      } catch {
        // ignore
      }
    } else if (closingPeerId) {
      void fetch(`/api/webrtc/peers/${encodeURIComponent(closingPeerId)}`, { method: "DELETE" }).catch(() => {});
    }
    this.teardownPeerOnly();
    this.phase = "disconnected";
    this.emitStatus();
  }

  public onEvent(listener: (ev: WebRtcIncomingEvent) => void): () => void {
    this.eventListeners.add(listener);
    return () => this.eventListeners.delete(listener);
  }

  public onAudioChunk(listener: (chunk: WebRtcBinaryAudioChunk) => void): () => void {
    this.audioChunkListeners.add(listener);
    return () => this.audioChunkListeners.delete(listener);
  }

  public onStatus(listener: (snap: WebRtcStatusSnapshot) => void): () => void {
    this.statusListeners.add(listener);
    listener(this.getSnapshot());
    return () => this.statusListeners.delete(listener);
  }
}
