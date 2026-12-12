import React from "react";
import { MicOrb } from "../components/MicOrb";
import { TranscriptView } from "../components/TranscriptView";
import { useVoiceAssistant } from "../hooks/useVoiceAssistant";

export const HomePage: React.FC = () => {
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
  } = useVoiceAssistant();

  const handleToggleMic = () => {
    if (isMicActive) {
      void stopListening();
    } else {
      void startListening();
    }
  };

  return (
    <div className="app-shell">
      <header className="title-bar">
        <span className={`brand-dot ${isMicActive ? "live" : ""}`} aria-hidden="true" />
        <h1>{aiTitle}</h1>
      </header>

      <main className="chat-window">
        <TranscriptView messages={messages} callEnded={callEnded} />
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
  );
};
