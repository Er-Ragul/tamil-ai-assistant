import React, { useEffect, useState } from "react";
import { ArrowLeft, Eye, EyeOff, Lock, ShieldCheck, AlertCircle, Loader2 } from "lucide-react";
import { ledgerCheckSession, ledgerLogin } from "../services/apiClient";

interface LoginPageProps {
  onNavigate: (path: string) => void;
  onAuthenticated: () => void;
}

export const LoginPage: React.FC<LoginPageProps> = ({ onNavigate, onAuthenticated }) => {
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [checking, setChecking] = useState(true);
  const [configured, setConfigured] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    void ledgerCheckSession().then((res) => {
      if (!active) return;
      setConfigured(res.configured);
      if (res.authenticated) {
        onAuthenticated();
        onNavigate("/ledger");
        return;
      }
      setChecking(false);
    });
    return () => {
      active = false;
    };
  }, [onAuthenticated, onNavigate]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    if (!password.trim()) {
      setError("Please enter the Ledger password.");
      return;
    }
    setSubmitting(true);
    try {
      await ledgerLogin(password);
      setPassword("");
      onAuthenticated();
      onNavigate("/ledger");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Invalid password.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="login-page">
      <header className="cp-header">
        <div className="cp-header-inner">
          <div className="cp-brand">
            <svg className="cp-brand-icon" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
              <path d="M12 2a2 2 0 0 1 2 2v4.536l3.928-2.268a2 2 0 1 1 2 3.464L16 12l3.928 2.268a2 2 0 1 1-2 3.464L14 15.464V20a2 2 0 1 1-4 0v-4.536l-3.928 2.268a2 2 0 1 1-2-3.464L8 12 4.072 9.732a2 2 0 1 1 2-3.464L10 8.536V4a2 2 0 0 1 2-2z" />
            </svg>
            <span className="cp-brand-title">State Ledger</span>
            <span className="cp-pill cp-pill-neutral hide-sm">Protected Configuration</span>
          </div>

          <div className="cp-header-actions">
            <button
              type="button"
              className="cp-btn cp-btn-secondary"
              onClick={() => onNavigate("/")}
            >
              <ArrowLeft size={15} aria-hidden="true" />
              <span>Voice Assistant</span>
            </button>
          </div>
        </div>
      </header>

      <main className="login-main">
        <section className="login-card" aria-labelledby="login-heading">
          <div className="login-brand-row">
            <div className="login-badge" aria-hidden="true">
              <ShieldCheck size={22} />
            </div>
            <div>
              <span className="cp-pill cp-pill-primary">states_config.json</span>
            </div>
          </div>

          <div>
            <h1 id="login-heading" className="login-title">
              Ledger Sign In
            </h1>
            <p className="login-subtitle">
              Enter your administrator password to unlock and edit personas, conversation states,
              templates, and the hospital doctor roster.
            </p>
          </div>

          {!configured && (
            <div className="cp-alert-warn" role="alert">
              <AlertCircle size={18} style={{ flexShrink: 0 }} />
              <span>
                <code>LEDGER_PASSWORD_HASH</code> is not set in <code>.env</code>. Run{" "}
                <code>python3 scripts/set_ledger_password.py --write-env</code>.
              </span>
            </div>
          )}

          {error && (
            <div className="cp-alert-error" role="alert">
              <AlertCircle size={17} style={{ flexShrink: 0 }} />
              <span>{error}</span>
            </div>
          )}

          {checking ? (
            <div style={{ display: "flex", alignItems: "center", gap: 10, color: "var(--on-surface-variant)", fontSize: 13 }}>
              <Loader2 size={16} className="spin" />
              <span>Checking active session...</span>
            </div>
          ) : (
            <form className="login-form" onSubmit={handleSubmit}>
              <label className="cp-field">
                <span className="cp-label">Password</span>
                <div className="cp-input-wrap">
                  <Lock size={16} className="cp-input-left-icon" aria-hidden="true" />
                  <input
                    id="ledger-password-input"
                    type={showPassword ? "text" : "password"}
                    className="cp-input cp-input-with-icon cp-input-with-right"
                    placeholder="Enter ledger password"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    autoFocus
                    autoComplete="current-password"
                    disabled={submitting || !configured}
                  />
                  <button
                    type="button"
                    className="cp-input-right-btn"
                    onClick={() => setShowPassword((v) => !v)}
                    aria-label={showPassword ? "Hide password" : "Show password"}
                  >
                    {showPassword ? <EyeOff size={16} /> : <Eye size={16} />}
                  </button>
                </div>
              </label>

              <button
                type="submit"
                className="cp-btn cp-btn-primary"
                style={{ width: "100%", padding: "10px 16px", fontSize: 14 }}
                disabled={submitting || !configured}
              >
                {submitting ? (
                  <>
                    <Loader2 size={16} className="spin" />
                    <span>Verifying...</span>
                  </>
                ) : (
                  <>
                    <Lock size={15} />
                    <span>Unlock State Ledger</span>
                  </>
                )}
              </button>
            </form>
          )}
        </section>
      </main>
    </div>
  );
};
