import React, { useEffect, useRef, useState } from "react";
import { Play, Square, User, Bot } from "lucide-react";
import type { ChatMessage } from "../types/conversation";

interface TranscriptViewProps {
  messages: ChatMessage[];
  showDiagnostics: boolean;
}

export const TranscriptView: React.FC<TranscriptViewProps> = ({ messages, showDiagnostics }) => {
  const endRef = useRef<HTMLDivElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [playingId, setPlayingId] = useState<string | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  useEffect(() => {
    return () => {
      audioRef.current?.pause();
    };
  }, []);

  const togglePlay = (msg: ChatMessage) => {
    if (!msg.audioUrl) return;
    if (playingId === msg.id) {
      audioRef.current?.pause();
      setPlayingId(null);
      return;
    }
    if (audioRef.current) {
      audioRef.current.pause();
    }
    const audio = new Audio(msg.audioUrl);
    audioRef.current = audio;
    setPlayingId(msg.id);
    audio.onended = () => setPlayingId(null);
    audio.onerror = () => setPlayingId(null);
    void audio.play().catch(() => setPlayingId(null));
  };

  if (messages.length === 0) {
    return (
      <div className="transcript-empty">
        <p className="empty-ta">வணக்கம்! தமிழில் பேசுங்கள் அல்லது கீழே தட்டச்சு செய்யுங்கள்.</p>
        <p className="empty-en">
          100% local voice assistant — Silero VAD, Parakeet-Tamil-Kili INT8, Gemma 4 E2B (Casual Tanglish), and Ninada v5.1.2 24 kHz ONNX.
        </p>
        <div className="sample-hints">
          <span>"வணக்கம், எப்படி இருக்கிறீர்கள்?"</span>
          <span>"Inniku oru quick Tamil tip sollu"</span>
          <span>"இன்று நேரம் என்ன?"</span>
        </div>
      </div>
    );
  }

  return (
    <div className="transcript-list" role="log" aria-live="polite">
      {messages.map((msg) => (
        <div key={msg.id} className={`msg-row ${msg.role}`}>
          <div className="msg-avatar">
            {msg.role === "user" ? <User size={16} /> : <Bot size={16} />}
          </div>
          <div className="msg-bubble">
            <div className="msg-text">
              {msg.text}
              {msg.streaming && <span className="typing-cursor">▍</span>}
            </div>
            <div className="msg-footer">
              <span className="msg-time">
                {new Date(msg.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
              </span>
              {msg.audioUrl && (
                <button
                  type="button"
                  className="msg-play-btn"
                  onClick={() => togglePlay(msg)}
                  title={playingId === msg.id ? "Stop replay" : "Replay Tamil audio"}
                >
                  {playingId === msg.id ? <Square size={12} /> : <Play size={12} />}
                  <span>{playingId === msg.id ? "Stop" : "Replay"}</span>
                </button>
              )}
              {showDiagnostics && msg.metrics && (
                <span className="msg-metrics">
                  {msg.metrics.sttRecognitionMs !== undefined && `STT ${msg.metrics.sttRecognitionMs}ms · `}
                  {msg.metrics.llmFirstTokenMs !== undefined && `TTFT ${msg.metrics.llmFirstTokenMs}ms · `}
                  {msg.metrics.ttsGenerationMs !== undefined && `TTS ${msg.metrics.ttsGenerationMs}ms · `}
                  {msg.metrics.endToEndMs !== undefined && `E2E ${msg.metrics.endToEndMs}ms`}
                </span>
              )}
            </div>
          </div>
        </div>
      ))}
      <div ref={endRef} />
    </div>
  );
};
