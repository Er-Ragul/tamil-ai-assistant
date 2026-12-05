import React, { useEffect, useState } from "react";
import { X, RefreshCw, Trash2, Cpu, Download, Save, FileText } from "lucide-react";
import {
  applySystemPromptPreset,
  fetchSystemPrompt,
  saveSystemPrompt,
  type PromptPreset,
} from "../services/apiClient";
import type { AppSettings, ModelsStatusResponse, ModelStatusValue } from "../types/conversation";

interface SettingsDrawerProps {
  open: boolean;
  onClose: () => void;
  settings: AppSettings;
  onUpdateSettings: (patch: Partial<AppSettings>) => void;
  modelsStatus: ModelsStatusResponse | null;
  browserTtsStatus: "idle" | "loading" | "ready" | "error";
  vadProvider: "wasm" | "webgpu";
  onRefreshModels: () => void;
  onLoadModel: (modelId: string) => void;
  onUnloadAll: () => void;
}

const STATUS_BADGE: Record<ModelStatusValue, { text: string; cls: string }> = {
  not_downloaded: { text: "Not Downloaded", cls: "badge-muted" },
  downloading: { text: "Downloading", cls: "badge-info" },
  loading: { text: "Cached / Idle", cls: "badge-warn" },
  ready: { text: "Ready", cls: "badge-ok" },
  error: { text: "Error", cls: "badge-err" },
};

export const SettingsDrawer: React.FC<SettingsDrawerProps> = ({
  open,
  onClose,
  settings,
  onUpdateSettings,
  modelsStatus,
  browserTtsStatus,
  vadProvider,
  onRefreshModels,
  onLoadModel,
  onUnloadAll,
}) => {
  const [promptText, setPromptText] = useState("");
  const [promptPath, setPromptPath] = useState("prompts/system_prompt.txt");
  const [presets, setPresets] = useState<PromptPreset[]>([]);
  const [selectedPreset, setSelectedPreset] = useState("");
  const [promptSaving, setPromptSaving] = useState(false);
  const [promptMsg, setPromptMsg] = useState<string | null>(null);

  const loadPromptFromServer = async () => {
    try {
      const info = await fetchSystemPrompt();
      setPromptText(info.content);
      setPromptPath(info.file_path);
      setPresets(info.presets);
      if (info.presets.length > 0 && !selectedPreset) {
        setSelectedPreset(info.presets[0].id);
      }
      setPromptMsg(null);
    } catch (err) {
      setPromptMsg(err instanceof Error ? err.message : String(err));
    }
  };

  useEffect(() => {
    if (open) {
      void loadPromptFromServer();
    }
  }, [open]);

  if (!open) return null;

  const handleSavePrompt = async () => {
    setPromptSaving(true);
    setPromptMsg(null);
    try {
      const info = await saveSystemPrompt(promptText);
      setPromptText(info.content);
      setPromptMsg("Saved to prompt file — active immediately on next reply.");
    } catch (err) {
      setPromptMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setPromptSaving(false);
    }
  };

  const handleApplyPreset = async () => {
    if (!selectedPreset) return;
    setPromptSaving(true);
    setPromptMsg(null);
    try {
      const info = await applySystemPromptPreset(selectedPreset);
      setPromptText(info.content);
      setPromptMsg(`Loaded "${selectedPreset}" preset into prompt file.`);
    } catch (err) {
      setPromptMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setPromptSaving(false);
    }
  };

  const modelsList = modelsStatus ? Object.values(modelsStatus.models) : [];

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside className="settings-drawer" onClick={(e) => e.stopPropagation()} aria-label="Settings">
        <div className="drawer-header">
          <h2>Settings & Local Models</h2>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close settings">
            <X size={20} />
          </button>
        </div>

        <div className="drawer-body">
          <section className="settings-section">
            <div className="section-header-row">
              <h3>Assistant Role & Prompt File</h3>
              <button
                type="button"
                className="icon-btn"
                onClick={() => void loadPromptFromServer()}
                title="Reload prompt from disk"
              >
                <RefreshCw size={15} />
              </button>
            </div>
            <p className="section-note">
              <FileText size={12} style={{ verticalAlign: "-2px", marginRight: 4 }} />
              Live file: <code>{promptPath}</code> (changes take effect immediately — no restart needed).
            </p>

            {presets.length > 0 && (
              <div className="preset-row">
                <select
                  value={selectedPreset}
                  onChange={(e) => setSelectedPreset(e.target.value)}
                  aria-label="Prompt role preset"
                >
                  {presets.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  className="secondary-btn"
                  disabled={promptSaving || !selectedPreset}
                  onClick={() => void handleApplyPreset()}
                >
                  Load Preset
                </button>
              </div>
            )}

            <textarea
              className="prompt-editor"
              rows={7}
              value={promptText}
              onChange={(e) => setPromptText(e.target.value)}
              placeholder="Define how the Tamil AI assistant should behave (e.g., hospital receptionist, tutor, support agent)..."
            />

            <div className="prompt-actions">
              <button
                type="button"
                className="secondary-btn"
                disabled={promptSaving || !promptText.trim()}
                onClick={() => void handleSavePrompt()}
              >
                <Save size={14} />
                <span>{promptSaving ? "Saving..." : "Save Prompt File"}</span>
              </button>
              {promptMsg && <span className="prompt-feedback">{promptMsg}</span>}
            </div>
          </section>
          <section className="settings-section">
            <h3>Voice Activity Detection (Silero VAD)</h3>
            <p className="section-note">
              Silero VAD detects speech start/end locally ({vadProvider.toUpperCase()}). It is not noise cancellation.
            </p>

            <label className="setting-row">
              <span>VAD Sensitivity Threshold ({settings.vadThreshold.toFixed(2)})</span>
              <input
                type="range"
                min={0.2}
                max={0.85}
                step={0.05}
                value={settings.vadThreshold}
                onChange={(e) => onUpdateSettings({ vadThreshold: Number(e.target.value) })}
              />
            </label>

            <label className="setting-row">
              <span>Silence Detection Duration ({settings.silenceDurationMs} ms)</span>
              <input
                type="range"
                min={400}
                max={2000}
                step={50}
                value={settings.silenceDurationMs}
                onChange={(e) => onUpdateSettings({ silenceDurationMs: Number(e.target.value) })}
              />
            </label>

            <label className="setting-row">
              <span>Min Speech Duration ({settings.minSpeechDurationMs} ms)</span>
              <input
                type="range"
                min={150}
                max={700}
                step={25}
                value={settings.minSpeechDurationMs}
                onChange={(e) => onUpdateSettings({ minSpeechDurationMs: Number(e.target.value) })}
              />
            </label>

            <label className="toggle-row">
              <input
                type="checkbox"
                checked={settings.highPassFilterEnabled}
                onChange={(e) => onUpdateSettings({ highPassFilterEnabled: e.target.checked })}
              />
              <span>Lightweight 85 Hz high-pass filter (reduces rumble)</span>
            </label>

            <label className="toggle-row">
              <input
                type="checkbox"
                checked={settings.noiseGateEnabled}
                onChange={(e) => onUpdateSettings({ noiseGateEnabled: e.target.checked })}
              />
              <span>Lightweight RMS noise gate</span>
            </label>
          </section>

          <section className="settings-section">
            <h3>Voice & Gemma 4 E2B Generation</h3>

            <label className="toggle-row">
              <input
                type="checkbox"
                checked={settings.voicePlaybackEnabled}
                onChange={(e) => onUpdateSettings({ voicePlaybackEnabled: e.target.checked })}
              />
              <span>Enable Tamil / Tanglish voice playback (Ninada v5.1.2 24 kHz ONNX)</span>
            </label>

            <label className="setting-row">
              <span>Ninada Voice</span>
              <select
                value={settings.ttsSpeakerId}
                onChange={(e) =>
                  onUpdateSettings({
                    ttsSpeakerId: Number(e.target.value),
                  })
                }
              >
                <option value={0}>Female — Tamil &amp; Indian English (Default)</option>
                <option value={1}>Male — Tamil &amp; Indian English</option>
              </select>
            </label>

            <label className="setting-row">
              <span>Ninada ONNX Tier</span>
              <select
                value={settings.ttsEmotionId}
                onChange={(e) =>
                  onUpdateSettings({
                    ttsEmotionId: Number(e.target.value),
                  })
                }
              >
                <option value={0}>Fast Real-Time (Mobile iSTFTNet 24 kHz — Default)</option>
                <option value={1}>Studio Quality (HiFi-GAN v1 24 kHz — Highest Clarity)</option>
              </select>
            </label>

            <label className="setting-row">
              <span>
                Playback Volume Boost ({Math.round(settings.ttsVolumeBoost * 100)}%)
              </span>
              <input
                type="range"
                min={1.0}
                max={3.0}
                step={0.1}
                value={settings.ttsVolumeBoost}
                onChange={(e) => onUpdateSettings({ ttsVolumeBoost: Number(e.target.value) })}
              />
            </label>

            <label className="setting-row">
              <span>
                Speaking Pace ({settings.ttsLengthScale.toFixed(2)} —{" "}
                {settings.ttsLengthScale >= 1.15
                  ? "Slow / Calm"
                  : settings.ttsLengthScale <= 0.92
                    ? "Fast"
                    : "Normal"}
                )
              </span>
              <input
                type="range"
                min={0.8}
                max={1.45}
                step={0.05}
                value={settings.ttsLengthScale}
                onChange={(e) => onUpdateSettings({ ttsLengthScale: Number(e.target.value) })}
              />
            </label>

            <label className="setting-row">
              <span>Max LLM Response Length ({settings.llmMaxTokens} tokens)</span>
              <input
                type="range"
                min={64}
                max={320}
                step={16}
                value={settings.llmMaxTokens}
                onChange={(e) => onUpdateSettings({ llmMaxTokens: Number(e.target.value) })}
              />
            </label>

            <label className="setting-row">
              <span>LLM Temperature ({settings.llmTemperature.toFixed(2)})</span>
              <input
                type="range"
                min={0.1}
                max={1.1}
                step={0.05}
                value={settings.llmTemperature}
                onChange={(e) => onUpdateSettings({ llmTemperature: Number(e.target.value) })}
              />
            </label>
          </section>

          <section className="settings-section">
            <h3>Low-End Hardware Optimization</h3>

            <label className="setting-row">
              <span>Browser ONNX Execution Provider</span>
              <select
                value={settings.executionProvider}
                onChange={(e) =>
                  onUpdateSettings({ executionProvider: e.target.value as "wasm" | "webgpu" })
                }
              >
                <option value="wasm">WebAssembly CPU (Default — Best for 4–8 GB RAM)</option>
                <option value="webgpu">WebGPU (Optional — auto falls back to CPU)</option>
              </select>
            </label>

            <label className="setting-row">
              <span>Ninada TTS Execution Location</span>
              <select
                value={settings.ttsExecutionMode}
                onChange={(e) =>
                  onUpdateSettings({
                    ttsExecutionMode: e.target.value as "browser-onnx" | "backend-onnx",
                  })
                }
              >
                <option value="backend-onnx">Local ONNX WebRTC Streaming (Default — Ninada v5.1.2 24 kHz)</option>
                <option value="browser-onnx">Client Request Mode (Auto-delegates to Local Ninada TTS)</option>
              </select>
            </label>

            <label className="toggle-row">
              <input
                type="checkbox"
                checked={settings.lowMemoryMode}
                onChange={(e) => onUpdateSettings({ lowMemoryMode: e.target.checked })}
              />
              <span>Low-Memory Mode (unload STT & TTS after each turn; for 4 GB RAM PCs)</span>
            </label>

            <label className="toggle-row">
              <input
                type="checkbox"
                checked={settings.showDiagnostics}
                onChange={(e) => onUpdateSettings({ showDiagnostics: e.target.checked })}
              />
              <span>Show Developer Performance Diagnostics</span>
            </label>

            <div className="memory-actions">
              <button type="button" className="secondary-btn" onClick={onUnloadAll}>
                <Trash2 size={14} />
                <span>Unload ONNX Models & Free RAM</span>
              </button>
              {modelsStatus?.memory && (
                <div className="mem-pill">
                  <Cpu size={14} />
                  <span>
                    Backend RSS: {modelsStatus.memory.process_rss_mb} MB · System Free:{" "}
                    {Math.round(modelsStatus.memory.system_available_mb)} MB
                  </span>
                </div>
              )}
            </div>
          </section>

          <section className="settings-section">
            <div className="section-header-row">
              <h3>Mandatory Local AI Models (4)</h3>
              <button type="button" className="icon-btn" onClick={onRefreshModels} title="Refresh status">
                <RefreshCw size={15} />
              </button>
            </div>

            <div className="model-cards">
              {modelsList.map((m) => {
                const badge = STATUS_BADGE[m.status] || STATUS_BADGE.error;
                return (
                  <div key={m.id} className="model-card">
                    <div className="model-card-top">
                      <div>
                        <div className="model-name">{m.display_name}</div>
                        <div className="model-meta">
                          {m.repo_id} · {m.expected_size_mb} MB · {m.license}
                        </div>
                      </div>
                      <span className={`badge ${badge.cls}`}>{badge.text}</span>
                    </div>
                    <div className="model-runtime">
                      {m.runtime}
                      {m.id === "ninada_tts" && settings.ttsExecutionMode === "browser-onnx" && (
                        <span> · Browser session: {browserTtsStatus}</span>
                      )}
                    </div>
                    {m.error && <div className="model-error">{m.error}</div>}
                    <div className="model-actions">
                      <button
                        type="button"
                        className="tiny-btn"
                        onClick={() => onLoadModel(m.id)}
                      >
                        <Download size={12} />
                        <span>{m.status === "error" ? "Retry" : m.downloaded ? "Load / Check" : "Download"}</span>
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        </div>
      </aside>
    </div>
  );
};
