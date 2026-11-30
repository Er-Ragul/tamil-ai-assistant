import React, { useState } from "react";
import { Settings, Trash2, Send, AlertCircle, X } from "lucide-react";
import { DiagnosticsPanel } from "../components/DiagnosticsPanel";
import { MicOrb } from "../components/MicOrb";
import { ModelStatusBar } from "../components/ModelStatusBar";
import { SettingsDrawer } from "../components/SettingsDrawer";
import { TranscriptView } from "../components/TranscriptView";
import { useVoiceAssistant } from "../hooks/useVoiceAssistant";

export const HomePage: React.FC = () => {
  const {
    state,
    messages,
    settings,
    modelsStatus,
    wsConnected,
    webrtcStatus,
    isMicActive,
    vadProb,
    vadSpeaking,
    vadProvider,
    browserTtsStatus,
    errorBanner,
    lastMetrics,
    clearError,
    updateSettings,
    startListening,
    stopListening,
    stopSpeakingAndCancel,
    sendTextMessage,
    clearConversation,
    refreshModels,
    triggerLoadModel,
    triggerUnloadAll,
  } = useVoiceAssistant();

  const [settingsOpen, setSettingsOpen] = useState(false);
  const [textInput, setTextInput] = useState("");

  const handleToggleMic = () => {
    if (isMicActive) {
      void stopListening();
    } else {
      void startListening();
    }
  };

  const handleSubmitText = (e: React.FormEvent) => {
    e.preventDefault();
    if (!textInput.trim()) return;
    sendTextMessage(textInput);
    setTextInput("");
  };

  const isMicPermissionError = errorBanner?.includes("MICROPHONE_PERMISSION_DENIED");

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="brand">
          <span className="brand-dot" />
          <div>
            <h1>Tamil Voice AI</h1>
            <span className="brand-sub">Local-First Tamil Assistant</span>
          </div>
        </div>

        <div className="top-actions">
          <ModelStatusBar
            modelsStatus={modelsStatus}
            wsConnected={wsConnected}
            onOpenSettings={() => setSettingsOpen(true)}
          />
          <button
            type="button"
            className="icon-btn"
            onClick={clearConversation}
            title="Clear conversation"
            aria-label="Clear conversation"
          >
            <Trash2 size={18} />
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={() => setSettingsOpen(true)}
            title="Settings & local models"
            aria-label="Open settings"
          >
            <Settings size={18} />
          </button>
        </div>
      </header>

      {errorBanner && (
        <div className="error-banner" role="alert">
          <AlertCircle size={18} />
          <div className="error-banner-body">
            <div>{errorBanner}</div>
            {isMicPermissionError && (
              <div className="error-hint">
                In Chrome/Edge: click the lock/tune icon next to the URL bar → Site settings → Microphone → Allow, then reload.
              </div>
            )}
          </div>
          <button type="button" className="icon-btn" onClick={clearError} aria-label="Dismiss error">
            <X size={16} />
          </button>
        </div>
      )}

      <main className="main-grid">
        <section className="voice-stage">
          <MicOrb
            state={state}
            isMicActive={isMicActive}
            vadProb={vadProb}
            vadSpeaking={vadSpeaking}
            onToggleMic={handleToggleMic}
            onStopSpeaking={stopSpeakingAndCancel}
          />
          {settings.showDiagnostics && (
            <DiagnosticsPanel
              metrics={lastMetrics}
              memory={modelsStatus?.memory}
              vadProvider={vadProvider}
              wsConnected={wsConnected}
              webrtcStatus={webrtcStatus}
            />
          )}
        </section>

        <section className="chat-stage">
          <TranscriptView messages={messages} showDiagnostics={settings.showDiagnostics} />

          <form className="text-composer" onSubmit={handleSubmitText}>
            <input
              type="text"
              value={textInput}
              onChange={(e) => setTextInput(e.target.value)}
              placeholder="தமிழில் அல்லது Tanglish-ல் தட்டச்சு செய்யுங்கள்... (Type Tamil or Tanglish)"
              aria-label="Type a message in Tamil or Tanglish"
            />
            <button type="submit" className="send-btn" disabled={!textInput.trim() || !wsConnected}>
              <Send size={17} />
            </button>
          </form>
        </section>
      </main>

      <SettingsDrawer
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        settings={settings}
        onUpdateSettings={updateSettings}
        modelsStatus={modelsStatus}
        browserTtsStatus={browserTtsStatus}
        vadProvider={vadProvider}
        onRefreshModels={refreshModels}
        onLoadModel={triggerLoadModel}
        onUnloadAll={triggerUnloadAll}
      />
    </div>
  );
};
