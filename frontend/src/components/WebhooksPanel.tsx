import React, { useCallback, useEffect, useState } from "react";
import {
  Webhook,
  Plus,
  Edit3,
  Trash2,
  Play,
  CheckCircle2,
  AlertCircle,
  Loader2,
  X,
  Save,
  Code2,
  Mail,
  MessageSquare,
  Send,
  Zap,
  ShieldAlert,
} from "lucide-react";
import {
  createFeatureWebhook,
  deleteFeatureWebhook,
  fetchFeatureWebhooks,
  testFeatureWebhook,
  updateFeatureWebhook,
  type N8nWebhookEntry,
} from "../services/apiClient";

interface WebhooksPanelProps {
  selectedPersona: string;
  onUnauthenticated: () => void;
  onNavigate: (path: string) => void;
  onWebhooksCountChange?: (count: number) => void;
}

const EMPTY_WEBHOOK: N8nWebhookEntry = {
  tool_name: "",
  display_name: "",
  channel: "automation",
  action: "execute",
  description: "",
  endpoint_url: "http://127.0.0.1:5678/webhook/",
  http_method: "POST",
  execution_mode: "autonomous_read_only",
  enabled: true,
  auth_header: "Authorization",
  auth_token: "",
  timeout_seconds: 15,
  trigger_keywords: [],
  default_params: {},
};

const CHANNEL_ICON = (ch: string) => {
  switch (ch.toLowerCase()) {
    case "email":
      return <Mail size={15} />;
    case "whatsapp":
      return <MessageSquare size={15} />;
    case "telegram":
      return <Send size={15} />;
    default:
      return <Webhook size={15} />;
  }
};

export const WebhooksPanel: React.FC<WebhooksPanelProps> = ({
  selectedPersona,
  onUnauthenticated,
  onNavigate,
  onWebhooksCountChange,
}) => {
  const [webhooks, setWebhooks] = useState<N8nWebhookEntry[]>([]);
  const [presets, setPresets] = useState<Partial<N8nWebhookEntry>[]>([]);
  const [reqExample, setReqExample] = useState<Record<string, unknown>>({});
  const [resExample, setResExample] = useState<Record<string, unknown>>({});
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [testingTool, setTestingTool] = useState<string | null>(null);
  const [testOutput, setTestOutput] = useState<{ tool: string; ok: boolean; payload: Record<string, unknown>; text: string } | null>(null);
  const [banner, setBanner] = useState<{ kind: "success" | "error"; text: string } | null>(null);
  const [showContract, setShowContract] = useState(false);

  // Modal / drawer state
  const [editing, setEditing] = useState<{ originalName: string | null; form: N8nWebhookEntry } | null>(null);
  const [keywordsText, setKeywordsText] = useState("");
  const [paramsText, setParamsText] = useState("{}");

  const loadWebhooks = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetchFeatureWebhooks(selectedPersona);
      setWebhooks(res.webhooks || []);
      setPresets(res.presets || []);
      setReqExample(res.standard_request_example || {});
      setResExample(res.standard_response_example || {});
      onWebhooksCountChange?.((res.webhooks || []).length);
    } catch (err) {
      if (err instanceof Error && err.message === "UNAUTHORIZED") {
        onUnauthenticated();
        onNavigate("/login");
        return;
      }
      setBanner({ kind: "error", text: err instanceof Error ? err.message : "Failed to load n8n webhooks." });
    } finally {
      setLoading(false);
    }
  }, [selectedPersona, onNavigate, onUnauthenticated, onWebhooksCountChange]);

  useEffect(() => {
    void loadWebhooks();
  }, [loadWebhooks]);

  const openEditor = (originalName: string | null, seed: Partial<N8nWebhookEntry>) => {
    const merged: N8nWebhookEntry = {
      ...EMPTY_WEBHOOK,
      ...seed,
      trigger_keywords: Array.isArray(seed.trigger_keywords) ? seed.trigger_keywords : [],
      default_params: seed.default_params && typeof seed.default_params === "object" ? seed.default_params : {},
    };
    setEditing({ originalName, form: merged });
    setKeywordsText(merged.trigger_keywords.join(", "));
    setParamsText(JSON.stringify(merged.default_params, null, 2));
    setBanner(null);
  };

  const handleSaveWebhook = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!editing) return;
    let parsedParams: Record<string, unknown> = {};
    try {
      parsedParams = paramsText.trim() ? (JSON.parse(paramsText) as Record<string, unknown>) : {};
      if (typeof parsedParams !== "object" || Array.isArray(parsedParams) || parsedParams === null) {
        throw new Error("Default params must be a JSON object.");
      }
    } catch (err) {
      setBanner({ kind: "error", text: err instanceof Error ? err.message : "Invalid JSON in Default Params." });
      return;
    }

    const payload: N8nWebhookEntry = {
      ...editing.form,
      trigger_keywords: keywordsText
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean),
      default_params: parsedParams,
    };

    setSaving(true);
    setBanner(null);
    try {
      const res = editing.originalName
        ? await updateFeatureWebhook(editing.originalName, payload, selectedPersona)
        : await createFeatureWebhook(payload, selectedPersona);
      setWebhooks(res.webhooks);
      onWebhooksCountChange?.(res.webhooks.length);
      setEditing(null);
      setBanner({
        kind: "success",
        text: `Saved n8n webhook "${res.webhook.display_name}" (${res.webhook.tool_name}) to tools_config.json — live immediately!`,
      });
    } catch (err) {
      if (err instanceof Error && err.message === "UNAUTHORIZED") {
        onUnauthenticated();
        onNavigate("/login");
        return;
      }
      setBanner({ kind: "error", text: err instanceof Error ? err.message : "Failed to save webhook." });
    } finally {
      setSaving(false);
    }
  };

  const handleToggleEnabled = async (wh: N8nWebhookEntry) => {
    setBanner(null);
    try {
      const res = await updateFeatureWebhook(wh.tool_name, { ...wh, enabled: !wh.enabled }, selectedPersona);
      setWebhooks(res.webhooks);
      onWebhooksCountChange?.(res.webhooks.length);
    } catch (err) {
      setBanner({ kind: "error", text: err instanceof Error ? err.message : "Failed to update webhook." });
    }
  };

  const handleDeleteWebhook = async (wh: N8nWebhookEntry) => {
    if (!window.confirm(`Delete n8n webhook "${wh.display_name}" (${wh.tool_name})?`)) return;
    setBanner(null);
    try {
      const res = await deleteFeatureWebhook(wh.tool_name, selectedPersona);
      setWebhooks(res.webhooks);
      onWebhooksCountChange?.(res.webhooks.length);
      setBanner({ kind: "success", text: `Deleted n8n webhook "${wh.tool_name}".` });
    } catch (err) {
      setBanner({ kind: "error", text: err instanceof Error ? err.message : "Failed to delete webhook." });
    }
  };

  const handleTestWebhook = async (wh: N8nWebhookEntry) => {
    setTestingTool(wh.tool_name);
    setTestOutput(null);
    setBanner(null);
    try {
      const res = await testFeatureWebhook(wh.tool_name, `Test ${wh.display_name}`, selectedPersona);
      setTestOutput({
        tool: wh.tool_name,
        ok: res.ok,
        payload: res.result,
        text: res.display_text,
      });
    } catch (err) {
      setBanner({ kind: "error", text: err instanceof Error ? err.message : "Webhook test failed." });
    } finally {
      setTestingTool(null);
    }
  };

  return (
    <section className="cp-card" aria-label="n8n Webhooks Management">
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 12,
          marginBottom: 16,
        }}
      >
        <div>
          <h2 style={{ margin: 0, fontSize: 16, fontWeight: 700, color: "var(--on-surface)" }}>
            n8n Webhook Automations
          </h2>
          <p style={{ margin: "4px 0 0", fontSize: 13, color: "var(--on-surface-variant)" }}>
            Add, modify, test, or delete n8n webhooks (Email, WhatsApp, Telegram, or custom workflows) using the
            Standard JSON Contract v1.0. Changes hot-reload into the voice assistant immediately.
          </p>
        </div>

        <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
          <button
            type="button"
            className="cp-btn cp-btn-secondary"
            onClick={() => setShowContract((v) => !v)}
          >
            <Code2 size={14} />
            <span>{showContract ? "Hide JSON Contract" : "Standard JSON Contract"}</span>
          </button>
          <button
            type="button"
            className="cp-btn cp-btn-primary"
            onClick={() => openEditor(null, EMPTY_WEBHOOK)}
          >
            <Plus size={14} />
            <span>Add Webhook</span>
          </button>
        </div>
      </div>

      {/* Quick-Add Presets */}
      {presets.length > 0 && (
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            gap: 8,
            marginBottom: 16,
            padding: "10px 12px",
            borderRadius: 10,
            background: "var(--surface-low)",
          }}
        >
          <span style={{ fontSize: 12, fontWeight: 600, color: "var(--on-surface-variant)" }}>
            Quick-add template:
          </span>
          {presets.map((p) => (
            <button
              key={p.tool_name}
              type="button"
              className="cp-btn cp-btn-secondary"
              style={{ padding: "5px 10px", fontSize: 12 }}
              onClick={() => openEditor(null, p)}
            >
              {CHANNEL_ICON(p.channel || "automation")}
              <span>+ {p.display_name}</span>
            </button>
          ))}
        </div>
      )}

      {banner && (
        <div
          className={banner.kind === "success" ? "cp-alert-success" : "cp-alert-error"}
          role="status"
          style={{ marginBottom: 14, justifyContent: "space-between" }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            {banner.kind === "success" ? <CheckCircle2 size={17} /> : <AlertCircle size={17} />}
            <span>{banner.text}</span>
          </div>
          <button type="button" className="cp-btn-icon" onClick={() => setBanner(null)} aria-label="Dismiss">
            <X size={14} />
          </button>
        </div>
      )}

      {/* Standard JSON Request/Response Contract Reference */}
      {showContract && (
        <div className="form-grid-2" style={{ marginBottom: 18 }}>
          <div>
            <div className="cp-label" style={{ marginBottom: 6 }}>
              Standard Request JSON (AI → n8n Webhook POST)
            </div>
            <pre className="ops-cmd-code" style={{ maxHeight: 260 }}>
              <code>{JSON.stringify(reqExample, null, 2)}</code>
            </pre>
          </div>
          <div>
            <div className="cp-label" style={{ marginBottom: 6 }}>
              Standard Response JSON (n8n Webhook → AI)
            </div>
            <pre className="ops-cmd-code" style={{ maxHeight: 260 }}>
              <code>{JSON.stringify(resExample, null, 2)}</code>
            </pre>
          </div>
        </div>
      )}

      {/* Live Test Output */}
      {testOutput && (
        <div
          className={testOutput.ok ? "cp-alert-success" : "cp-alert-error"}
          style={{ marginBottom: 16, flexDirection: "column", alignItems: "stretch", gap: 8 }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <strong>
              Test Result ({testOutput.tool}): {testOutput.ok ? "OK" : "Failed"}
            </strong>
            <button type="button" className="cp-btn-icon" onClick={() => setTestOutput(null)}>
              <X size={14} />
            </button>
          </div>
          <div style={{ fontSize: 13 }}>{testOutput.text}</div>
          <pre className="ops-cmd-code" style={{ maxHeight: 180 }}>
            <code>{JSON.stringify(testOutput.payload, null, 2)}</code>
          </pre>
        </div>
      )}

      {/* Webhooks List */}
      {loading ? (
        <div style={{ display: "flex", alignItems: "center", gap: 8, padding: 16, color: "var(--on-surface-variant)" }}>
          <Loader2 size={16} className="spin" />
          <span>Loading n8n webhooks...</span>
        </div>
      ) : webhooks.length === 0 ? (
        <div
          style={{
            padding: 28,
            textAlign: "center",
            borderRadius: 10,
            border: "1px dashed var(--outline-variant)",
            color: "var(--on-surface-variant)",
          }}
        >
          No n8n webhooks configured yet. Click <strong>Add Webhook</strong> or pick a quick-add template above.
        </div>
      ) : (
        <div style={{ display: "grid", gap: 12 }}>
          {webhooks.map((wh) => (
            <div
              key={wh.tool_name}
              style={{
                padding: 14,
                borderRadius: 12,
                border: "1px solid var(--outline-variant)",
                background: wh.enabled ? "var(--surface-lowest)" : "var(--surface-low)",
                opacity: wh.enabled ? 1 : 0.72,
              }}
            >
              <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", gap: 10, alignItems: "flex-start" }}>
                <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                  <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 8 }}>
                    <span style={{ display: "inline-flex", alignItems: "center", gap: 6, fontWeight: 700, fontSize: 14.5 }}>
                      {CHANNEL_ICON(wh.channel)}
                      {wh.display_name}
                    </span>
                    <code style={{ fontSize: 12, padding: "2px 6px", borderRadius: 6, background: "var(--surface-container)" }}>
                      {wh.tool_name}
                    </code>
                    <span className="cp-pill cp-pill-primary">{wh.channel}/{wh.action}</span>
                    <span
                      className={`cp-pill ${
                        wh.execution_mode === "human_in_the_loop" ? "cp-pill-warning" : "cp-pill-booked"
                      }`}
                    >
                      {wh.execution_mode === "human_in_the_loop" ? (
                        <>
                          <ShieldAlert size={11} />
                          <span>Human-in-the-Loop</span>
                        </>
                      ) : (
                        <>
                          <Zap size={11} />
                          <span>Autonomous Read-Only</span>
                        </>
                      )}
                    </span>
                  </div>
                  <div style={{ fontSize: 12.5, color: "var(--on-surface-variant)" }}>{wh.description}</div>
                  <div className="mono-text" style={{ fontSize: 12, color: "var(--primary)", wordBreak: "break-all" }}>
                    {wh.http_method} {wh.endpoint_url}
                  </div>
                  {wh.trigger_keywords.length > 0 && (
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 5, marginTop: 4 }}>
                      {wh.trigger_keywords.map((kw) => (
                        <span
                          key={kw}
                          style={{
                            fontSize: 11,
                            padding: "2px 7px",
                            borderRadius: 999,
                            background: "var(--surface-container)",
                            color: "var(--on-surface-variant)",
                          }}
                        >
                          {kw}
                        </span>
                      ))}
                    </div>
                  )}
                </div>

                <div style={{ display: "flex", flexWrap: "wrap", gap: 6, alignItems: "center" }}>
                  <button
                    type="button"
                    className={`cp-btn ${wh.enabled ? "cp-btn-secondary" : "cp-btn-subtle"}`}
                    style={{ padding: "5px 10px", fontSize: 12 }}
                    onClick={() => void handleToggleEnabled(wh)}
                  >
                    {wh.enabled ? "Enabled" : "Disabled"}
                  </button>
                  <button
                    type="button"
                    className="cp-btn cp-btn-secondary"
                    style={{ padding: "5px 10px", fontSize: 12 }}
                    disabled={testingTool === wh.tool_name}
                    onClick={() => void handleTestWebhook(wh)}
                    title="Send a live Standard Contract v1.0 test POST"
                  >
                    {testingTool === wh.tool_name ? <Loader2 size={13} className="spin" /> : <Play size={13} />}
                    <span>Test</span>
                  </button>
                  <button
                    type="button"
                    className="cp-btn cp-btn-secondary"
                    style={{ padding: "5px 10px", fontSize: 12 }}
                    onClick={() => openEditor(wh.tool_name, wh)}
                  >
                    <Edit3 size={13} />
                    <span>Edit</span>
                  </button>
                  <button
                    type="button"
                    className="cp-btn cp-btn-subtle"
                    style={{ padding: "5px 9px", color: "var(--cancelled)" }}
                    onClick={() => void handleDeleteWebhook(wh)}
                    title="Delete webhook"
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Add / Edit Webhook Slide-Over Drawer */}
      {editing && (
        <div className="drawer-backdrop" role="dialog" aria-modal="true" aria-label="Configure n8n Webhook">
          <form className="drawer-panel" onSubmit={(e) => void handleSaveWebhook(e)}>
            <div className="drawer-head">
              <h3>{editing.originalName ? `Edit Webhook: ${editing.originalName}` : "Add n8n Webhook"}</h3>
              <button type="button" className="cp-btn-icon" onClick={() => setEditing(null)} aria-label="Close">
                <X size={18} />
              </button>
            </div>

            <div className="drawer-body" style={{ display: "grid", gap: 12 }}>
              <div className="form-grid-2">
                <label className="cp-field">
                  <span className="cp-label">Tool Name (function ID)</span>
                  <input
                    type="text"
                    required
                    className="cp-input mono-text"
                    placeholder="e.g. check_email, send_whatsapp"
                    value={editing.form.tool_name}
                    onChange={(e) =>
                      setEditing({ ...editing, form: { ...editing.form, tool_name: e.target.value } })
                    }
                  />
                </label>
                <label className="cp-field">
                  <span className="cp-label">Display Name</span>
                  <input
                    type="text"
                    required
                    className="cp-input"
                    placeholder="e.g. Check Email"
                    value={editing.form.display_name}
                    onChange={(e) =>
                      setEditing({ ...editing, form: { ...editing.form, display_name: e.target.value } })
                    }
                  />
                </label>
              </div>

              <div className="form-grid-3">
                <label className="cp-field">
                  <span className="cp-label">Channel</span>
                  <select
                    className="cp-select"
                    value={editing.form.channel}
                    onChange={(e) =>
                      setEditing({ ...editing, form: { ...editing.form, channel: e.target.value } })
                    }
                  >
                    <option value="email">email</option>
                    <option value="whatsapp">whatsapp</option>
                    <option value="telegram">telegram</option>
                    <option value="slack">slack</option>
                    <option value="sms">sms</option>
                    <option value="calendar">calendar</option>
                    <option value="automation">automation</option>
                  </select>
                </label>
                <label className="cp-field">
                  <span className="cp-label">Action</span>
                  <input
                    type="text"
                    className="cp-input mono-text"
                    placeholder="check / send / search"
                    value={editing.form.action}
                    onChange={(e) =>
                      setEditing({ ...editing, form: { ...editing.form, action: e.target.value } })
                    }
                  />
                </label>
                <label className="cp-field">
                  <span className="cp-label">HTTP Method</span>
                  <select
                    className="cp-select"
                    value={editing.form.http_method}
                    onChange={(e) =>
                      setEditing({ ...editing, form: { ...editing.form, http_method: e.target.value } })
                    }
                  >
                    <option value="POST">POST</option>
                    <option value="GET">GET</option>
                    <option value="PUT">PUT</option>
                    <option value="PATCH">PATCH</option>
                  </select>
                </label>
              </div>

              <label className="cp-field">
                <span className="cp-label">n8n Webhook URL</span>
                <input
                  type="url"
                  required
                  className="cp-input mono-text"
                  placeholder="http://127.0.0.1:5678/webhook/ai-check-email"
                  value={editing.form.endpoint_url}
                  onChange={(e) =>
                    setEditing({ ...editing, form: { ...editing.form, endpoint_url: e.target.value } })
                  }
                />
              </label>

              <div className="form-grid-2">
                <label className="cp-field">
                  <span className="cp-label">Execution Mode</span>
                  <select
                    className="cp-select"
                    value={editing.form.execution_mode}
                    onChange={(e) =>
                      setEditing({ ...editing, form: { ...editing.form, execution_mode: e.target.value } })
                    }
                  >
                    <option value="autonomous_read_only">Autonomous Read-Only (immediate)</option>
                    <option value="human_in_the_loop">Human-in-the-Loop (require approval)</option>
                  </select>
                </label>
                <label className="cp-field">
                  <span className="cp-label">Timeout (seconds)</span>
                  <input
                    type="number"
                    min={2}
                    max={60}
                    className="cp-input"
                    value={editing.form.timeout_seconds}
                    onChange={(e) =>
                      setEditing({
                        ...editing,
                        form: { ...editing.form, timeout_seconds: Number(e.target.value) || 15 },
                      })
                    }
                  />
                </label>
              </div>

              <label className="cp-field">
                <span className="cp-label">Description (used by LLM function calling)</span>
                <input
                  type="text"
                  className="cp-input"
                  placeholder="What does this n8n automation do?"
                  value={editing.form.description}
                  onChange={(e) =>
                    setEditing({ ...editing, form: { ...editing.form, description: e.target.value } })
                  }
                />
              </label>

              <label className="cp-field">
                <span className="cp-label">Voice Trigger Keywords (comma-separated Tamil, Tanglish, or English)</span>
                <textarea
                  rows={2}
                  className="cp-input"
                  placeholder="email, mail, gmail, inbox, மெயில், இமெயில்"
                  value={keywordsText}
                  onChange={(e) => setKeywordsText(e.target.value)}
                />
              </label>

              <label className="cp-field">
                <span className="cp-label">Default Params JSON (sent inside standard `params` object)</span>
                <textarea
                  rows={4}
                  className="cp-input mono-text"
                  value={paramsText}
                  onChange={(e) => setParamsText(e.target.value)}
                />
              </label>

              <div className="form-grid-2">
                <label className="cp-field">
                  <span className="cp-label">Auth Header (optional)</span>
                  <input
                    type="text"
                    className="cp-input mono-text"
                    placeholder="Authorization or X-AI-Token"
                    value={editing.form.auth_header}
                    onChange={(e) =>
                      setEditing({ ...editing, form: { ...editing.form, auth_header: e.target.value } })
                    }
                  />
                </label>
                <label className="cp-field">
                  <span className="cp-label">Auth Token (optional)</span>
                  <input
                    type="password"
                    className="cp-input mono-text"
                    placeholder="Leave blank if open"
                    value={editing.form.auth_token}
                    onChange={(e) =>
                      setEditing({ ...editing, form: { ...editing.form, auth_token: e.target.value } })
                    }
                  />
                </label>
              </div>

              <label style={{ display: "inline-flex", alignItems: "center", gap: 8, fontSize: 13.5, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={editing.form.enabled}
                  onChange={(e) =>
                    setEditing({ ...editing, form: { ...editing.form, enabled: e.target.checked } })
                  }
                />
                <span>Enabled (active for voice commands immediately)</span>
              </label>
            </div>

            <div className="drawer-foot">
              <button type="button" className="cp-btn cp-btn-secondary" onClick={() => setEditing(null)}>
                Cancel
              </button>
              <button type="submit" className="cp-btn cp-btn-primary" disabled={saving}>
                {saving ? <Loader2 size={14} className="spin" /> : <Save size={14} />}
                <span>{saving ? "Saving..." : "Save Webhook"}</span>
              </button>
            </div>
          </form>
        </div>
      )}
    </section>
  );
};
