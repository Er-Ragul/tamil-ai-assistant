import React from "react";
import { Activity } from "lucide-react";
import type { MemorySnapshot, TimingMetrics } from "../types/conversation";
import type { WebRtcStatusSnapshot } from "../services/webrtcClient";

interface DiagnosticsPanelProps {
  metrics: TimingMetrics | null;
  memory?: MemorySnapshot;
  vadProvider: "wasm" | "webgpu";
  wsConnected: boolean;
  webrtcStatus?: WebRtcStatusSnapshot;
}

export const DiagnosticsPanel: React.FC<DiagnosticsPanelProps> = ({
  metrics,
  memory,
  vadProvider,
  wsConnected,
  webrtcStatus,
}) => {
  return (
    <div className="diagnostics-panel">
      <div className="diag-title">
        <Activity size={14} />
        <span>Developer Performance Diagnostics</span>
      </div>
      <div className="diag-grid">
        <div className="diag-item">
          <span className="diag-k">VAD / frame</span>
          <span className="diag-v">{metrics?.vadDetectionMs !== undefined ? `${metrics.vadDetectionMs} ms` : "—"}</span>
        </div>
        <div className="diag-item">
          <span className="diag-k">STT (Parakeet)</span>
          <span className="diag-v">{metrics?.sttRecognitionMs !== undefined ? `${metrics.sttRecognitionMs} ms` : "—"}</span>
        </div>
        <div className="diag-item">
          <span className="diag-k">LLM TTFT</span>
          <span className="diag-v">{metrics?.llmFirstTokenMs !== undefined ? `${metrics.llmFirstTokenMs} ms` : "—"}</span>
        </div>
        <div className="diag-item">
          <span className="diag-k">LLM Total</span>
          <span className="diag-v">{metrics?.llmCompletionMs !== undefined ? `${metrics.llmCompletionMs} ms` : "—"}</span>
        </div>
        <div className="diag-item">
          <span className="diag-k">TTS (Ninada 24k)</span>
          <span className="diag-v">{metrics?.ttsGenerationMs !== undefined ? `${metrics.ttsGenerationMs} ms` : "—"}</span>
        </div>
        <div className="diag-item">
          <span className="diag-k">End-to-End</span>
          <span className="diag-v">{metrics?.endToEndMs !== undefined ? `${metrics.endToEndMs} ms` : "—"}</span>
        </div>
        <div className="diag-item">
          <span className="diag-k">Backend RSS</span>
          <span className="diag-v">{memory ? `${memory.process_rss_mb} MB` : "—"}</span>
        </div>
        <div className="diag-item">
          <span className="diag-k">Transport</span>
          <span className="diag-v">
            {vadProvider.toUpperCase()} · WebRTC {wsConnected ? "ON" : webrtcStatus?.phase?.toUpperCase() || "OFF"}
            {webrtcStatus?.iceState ? ` (${webrtcStatus.iceState})` : ""}
          </span>
        </div>
      </div>
    </div>
  );
};
