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
  const items = [
    { label: "VAD", status: m?.silero_vad?.status ?? "loading" },
    { label: "STT", status: m?.indicconformer_stt?.status ?? "loading" },
    { label: "Gemma 4", status: m?.gemma_llm?.status ?? "loading" },
    { label: "TTS", status: m?.rasa_tts?.status ?? "loading" },
  ];

  return (
    <button type="button" className="model-status-bar" onClick={onOpenSettings} title="Inspect local AI models">
      <span className={`dot ${wsConnected ? "dot-ok" : "dot-err"}`} />
      <span className="bar-label">Local</span>
      {items.map((it) => (
        <span key={it.label} className={`mini-chip chip-${it.status}`}>
          {it.label}
        </span>
      ))}
    </button>
  );
};
