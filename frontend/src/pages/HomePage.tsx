import React from "react";
import { SlidersHorizontal, Radio } from "lucide-react";
import { MicOrb } from "../components/MicOrb";
import { TranscriptView } from "../components/TranscriptView";
import { useVoiceAssistant } from "../hooks/useVoiceAssistant";

interface HomePageProps {
  onNavigate?: (path: string) => void;
}

export const HomePage: React.FC<HomePageProps> = ({ onNavigate }) => {
  const {
    aiTitle,
    callEnded,
    state,
    messages,
    isMicActive,
    vadSpeaking,
    errorBanner,
    startListening,
    stopListening,
    respondToCommandApproval,
  } = useVoiceAssistant();

  const handleToggleMic = () => {
    if (isMicActive) {
      void stopListening();
    } else {
      void startListening();
    }
  };

  const handleOpenFeatures = () => {
    if (onNavigate) {
      onNavigate("/features");
    } else {
      window.location.href = "/features";
    }
  };

  return (
    <div className="voice-page">
      {/* Top Clinical Utility Header matching reference.html */}
      <header className="cp-header">
        <div className="cp-header-inner">
          <div className="cp-brand">
            <svg className="cp-brand-icon" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
              <path d="M12 2a2 2 0 0 1 2 2v4.536l3.928-2.268a2 2 0 1 1 2 3.464L16 12l3.928 2.268a2 2 0 1 1-2 3.464L14 15.464V20a2 2 0 1 1-4 0v-4.536l-3.928 2.268a2 2 0 1 1-2-3.464L8 12 4.072 9.732a2 2 0 1 1 2-3.464L10 8.536V4a2 2 0 0 1 2-2z" />
            </svg>
            <span className="cp-brand-title">{aiTitle}</span>
            <span className={`cp-pill hide-sm ${isMicActive ? "cp-pill-booked" : "cp-pill-primary"}`}>
              <span className="cp-pill-dot" aria-hidden="true" />
              <span>{isMicActive ? "Voice Live" : "Local AI Ready"}</span>
            </span>
          </div>

          <div className="cp-header-actions">
            <button
              type="button"
              className="cp-btn cp-btn-secondary"
              onClick={handleOpenFeatures}
              title="Open Features (States & n8n Webhooks manager)"
            >
              <SlidersHorizontal size={15} aria-hidden="true" />
              <span>Features</span>
            </button>
          </div>
        </div>
      </header>

      <div className="voice-workspace">
        <section className="voice-subhead">
          <div>
            <div className="voice-eyebrow">
              <Radio size={14} aria-hidden="true" />
              <span>Tamil &amp; Tanglish Voice Desk</span>
            </div>
            <h1 className="voice-headline">{aiTitle}</h1>
          </div>
          <div className="voice-meta-note hide-sm">
            <span>Full-Duplex Binary WebSocket · On-Device Local Pipeline</span>
          </div>
        </section>

        <main className="chat-window">
          <TranscriptView
            messages={messages}
            callEnded={callEnded}
            onCommandApproval={(approvalId, decision) => {
              void respondToCommandApproval(approvalId, decision);
            }}
          />
        </main>

        <footer className="mic-dock">
          {errorBanner && (
            <p className="mic-error" role="alert">
              {errorBanner}
            </p>
          )}
          <MicOrb
            state={state}
            isMicActive={isMicActive}
            vadSpeaking={vadSpeaking}
            onToggleMic={handleToggleMic}
          />
        </footer>
      </div>
    </div>
  );
};
