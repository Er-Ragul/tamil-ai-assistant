/**
 * WebSocket client for /ws/conversation with automatic reconnect and cancellation.
 */

export type WsIncomingEvent =
  | { type: "pong"; ts: number }
  | { type: "state"; turn_id?: string; state: string }
  | { type: "transcript"; turn_id: string; text: string; stt_recognition_ms: number; audio_duration_s: number }
  | { type: "llm_delta"; turn_id: string; token: string; first_token_ms: number }
  | { type: "llm_done"; turn_id: string; text: string; metrics: Record<string, number> }
  | {
      type: "tts_chunk";
      turn_id: string;
      seq: number;
      audio_base64: string;
      sample_rate: number;
      duration_s: number;
      tts_generation_ms: number;
    }
  | {
      type: "tts_audio";
      turn_id: string;
      audio_base64: string;
      sample_rate: number;
      duration_s: number;
      tts_generation_ms: number;
      normalized_text: string;
      metrics: Record<string, number>;
    }
  | { type: "turn_complete"; turn_id: string; tts_chunks_sent?: number; metrics: Record<string, number> }
  | { type: "cancelled"; turn_id?: string }
  | { type: "error"; turn_id?: string; code?: string; message: string };

export class ConversationWsClient {
  private ws: WebSocket | null = null;
  private reconnectTimer: number | null = null;
  private closedByUser = false;
  private listeners = new Set<(ev: WsIncomingEvent) => void>();
  private statusListeners = new Set<(connected: boolean) => void>();

  public get isConnected(): boolean {
    return this.ws !== null && this.ws.readyState === WebSocket.OPEN;
  }

  public connect(): void {
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    this.closedByUser = false;

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${window.location.host}/ws/conversation`;
    const ws = new WebSocket(url);
    this.ws = ws;

    ws.onopen = () => {
      this.notifyStatus(true);
    };

    ws.onmessage = (evt) => {
      try {
        const parsed = JSON.parse(evt.data) as WsIncomingEvent;
        this.listeners.forEach((fn) => fn(parsed));
      } catch {
        // ignore malformed frames
      }
    };

    ws.onclose = () => {
      this.ws = null;
      this.notifyStatus(false);
      if (!this.closedByUser) {
        this.scheduleReconnect();
      }
    };

    ws.onerror = () => {
      // onclose handles reconnect
    };
  }

  private scheduleReconnect(): void {
    if (this.reconnectTimer !== null) return;
    this.reconnectTimer = window.setTimeout(() => {
      this.reconnectTimer = null;
      if (!this.closedByUser) this.connect();
    }, 2000);
  }

  public disconnect(): void {
    this.closedByUser = true;
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.notifyStatus(false);
  }

  public send(payload: Record<string, unknown>): boolean {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      return false;
    }
    this.ws.send(JSON.stringify(payload));
    return true;
  }

  public sendCancel(): void {
    this.send({ type: "cancel" });
  }

  public onEvent(listener: (ev: WsIncomingEvent) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  public onStatus(listener: (connected: boolean) => void): () => void {
    this.statusListeners.add(listener);
    return () => this.statusListeners.delete(listener);
  }

  private notifyStatus(connected: boolean): void {
    this.statusListeners.forEach((fn) => fn(connected));
  }
}
