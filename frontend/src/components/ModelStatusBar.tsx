import React from "react";
import type { ModelsStatusResponse } from "../types/conversation";

interface ModelStatusBarProps {
  modelsStatus: ModelsStatusResponse | null;
  wsConnected: boolean;
  onOpenSettings: () => void;
}

export const ModelStatusBar: React.FC<ModelStatusBarProps> = ({
  modelsStatus,
  wsConnected,
  onOpenSettings,
}) => {
  const m = modelsStatus?.models;
  const llmInfo = m?.llm ?? m?.gemma_llm;
  const llmDisplay = llmInfo?.display_name ?? "";
  const llmLabel = llmDisplay.toLowerCase().includes("qwen")
    ? "Qwen 3.5"
    : llmDisplay.toLowerCase().includes("gemma")
      ? "Gemma 4"
      : "LLM";
  const items = [
    { label: "VAD", status: m?.silero_vad?.status ?? "loading" },
    { label: "STT", status: (m?.tinyasr_stt ?? m?.parakeet_tamil_stt)?.status ?? "loading" },
    { label: llmLabel, status: llmInfo?.status ?? "loading" },
    { label: "TTS", status: m?.ninada_tts?.status ?? "loading" },
  ];

  return (
    <button
      type="button"
      className="model-status-bar"
      onClick={onOpenSettings}
      title={wsConnected ? "Binary WebSocket real-time voice connected — click to inspect models" : "WebSocket connecting..."}
    >
      <span className={`dot ${wsConnected ? "dot-ok" : "dot-err"}`} />
      <span className="bar-label">WebSocket</span>
      {items.map((it) => (
        <span key={it.label} className={`mini-chip chip-${it.status}`}>
          {it.label}
        </span>
      ))}
    </button>
  );
};
