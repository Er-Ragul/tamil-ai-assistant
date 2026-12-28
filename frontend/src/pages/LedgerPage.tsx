import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  ArrowLeft,
  Save,
  RefreshCw,
  LogOut,
  Plus,
  Search,
  Edit3,
  Trash2,
  X,
  CheckCircle2,
  AlertCircle,
  Copy,
  Stethoscope,
  Layers,
  Settings2,
  Code2,
  Users,
  GitBranch,
  Loader2,
  Clock,
  Link2,
  Globe,
} from "lucide-react";
import {
  fetchLedgerConfig,
  fetchLedgerEndpoints,
  ledgerLogout,
  saveLedgerConfig,
  saveLedgerEndpoints,
  type AppointmentEndpointSpec,
  type DoctorEntry,
  type PersonaConfigEntry,
  type StateEntry,
  type StatesConfigDocument,
} from "../services/apiClient";

interface LedgerPageProps {
  onNavigate: (path: string) => void;
  onUnauthenticated: () => void;
}

type LedgerTab = "states" | "doctors" | "endpoints" | "settings" | "json";

const DEFAULT_NEW_STATE: StateEntry = {
  description: "",
  intent: "keep",
  decision: "keep",
  priority: 50,
  keywords: [],
  negative_keywords: [],
  patterns: [],
  tool: null,
  next_states: [],
  llm_context: "",
  templates: [],
};

const DEFAULT_NEW_DOCTOR: DoctorEntry = {
  name: "",
  department: "",
  available: true,
  available_timing: "9:00 AM - 5:00 PM",
  aliases: [],
  specialty_keywords: [],
};

const TIME_SLOTS: string[] = [
  "6:00 AM", "6:30 AM", "7:00 AM", "7:30 AM", "8:00 AM", "8:30 AM",
  "9:00 AM", "9:30 AM", "10:00 AM", "10:30 AM", "11:00 AM", "11:30 AM",
  "12:00 PM", "12:30 PM", "1:00 PM", "1:30 PM", "2:00 PM", "2:30 PM",
  "3:00 PM", "3:30 PM", "4:00 PM", "4:30 PM", "5:00 PM", "5:30 PM",
  "6:00 PM", "6:30 PM", "7:00 PM", "7:30 PM", "8:00 PM", "8:30 PM",
  "9:00 PM", "9:30 PM", "10:00 PM", "10:30 PM", "11:00 PM",
];

function parseSimpleTimingRange(timing: string): { from: string; to: string } {
  const m = (timing || "").trim().match(/^(\d{1,2}:\d{2}\s*(?:AM|PM))\s*[-–]\s*(\d{1,2}:\d{2}\s*(?:AM|PM))$/i);
  if (m) {
    return { from: m[1].toUpperCase(), to: m[2].toUpperCase() };
  }
  return { from: "9:00 AM", to: "5:00 PM" };
}

const INTENT_OPTIONS = ["keep", "book", "reschedule", "cancel", "revoke", "chat"];

/* Reusable interactive chip/tag editor for keywords, aliases, patterns, etc. */
interface ChipListEditorProps {
  label: string;
  placeholder: string;
  items: string[];
  onChange: (next: string[]) => void;
  mono?: boolean;
}

const ChipListEditor: React.FC<ChipListEditorProps> = ({
  label,
  placeholder,
  items,
  onChange,
  mono = false,
}) => {
  const [draft, setDraft] = useState("");

  const addDraft = () => {
    const val = draft.trim();
    if (!val) return;
    if (!items.includes(val)) {
      onChange([...items, val]);
    }
    setDraft("");
  };

  return (
    <div className="cp-field">
      <span className="cp-label">
        {label} ({items.length})
      </span>
      <div className="chip-editor">
        {items.length > 0 && (
          <div className="chip-list">
            {items.map((item, idx) => (
              <span key={`${item}-${idx}`} className={`chip-item ${mono ? "mono-text" : ""}`}>
                <span>{item}</span>
                <button
                  type="button"
                  className="chip-remove"
                  onClick={() => onChange(items.filter((_, i) => i !== idx))}
                  aria-label={`Remove ${item}`}
                >
                  <X size={13} />
                </button>
              </span>
            ))}
          </div>
        )}
        <div className="chip-add-row">
          <input
            type="text"
            className={`cp-input ${mono ? "mono-text" : ""}`}
            placeholder={placeholder}
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                addDraft();
              }
            }}
          />
          <button type="button" className="cp-btn cp-btn-secondary" onClick={addDraft}>
            <Plus size={14} />
            <span>Add</span>
          </button>
        </div>
      </div>
    </div>
  );
};

export const LedgerPage: React.FC<LedgerPageProps> = ({ onNavigate, onUnauthenticated }) => {
  const [config, setConfig] = useState<StatesConfigDocument | null>(null);
  const [filePath, setFilePath] = useState("states_config.json");
  const [activeEnvPersona, setActiveEnvPersona] = useState("RECEPTIONIST");
  const [selectedPersona, setSelectedPersona] = useState("RECEPTIONIST");
  const [activeTab, setActiveTab] = useState<LedgerTab>("states");
  const [searchQuery, setSearchQuery] = useState("");
  const [intentFilter, setIntentFilter] = useState("all");
  const [availabilityFilter, setAvailabilityFilter] = useState<"all" | "available" | "unavailable">("all");

  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [statusBanner, setStatusBanner] = useState<{ kind: "success" | "error"; text: string } | null>(null);

  // State slide-over drawer
  const [editingState, setEditingState] = useState<{
    originalName: string | null;
    name: string;
    data: StateEntry;
  } | null>(null);

  // Doctor slide-over drawer
  const [editingDoctor, setEditingDoctor] = useState<{
    index: number | null;
    data: DoctorEntry;
  } | null>(null);

  // New persona modal / inline state
  const [addingPersona, setAddingPersona] = useState(false);
  const [newPersonaKey, setNewPersonaKey] = useState("");
  const [newPersonaDisplay, setNewPersonaDisplay] = useState("");
  const [newPersonaMode, setNewPersonaMode] = useState<"state_machine" | "conversational_nlp">("conversational_nlp");

  // Alias add inputs
  const [newAliasFrom, setNewAliasFrom] = useState("");
  const [newAliasTo, setNewAliasTo] = useState("");

  // Raw JSON editor state
  const [rawJsonText, setRawJsonText] = useState("");
  const [rawJsonError, setRawJsonError] = useState<string | null>(null);

  // Appointment Webhook URLs (.env) editor state
  const [endpoints, setEndpoints] = useState<Record<string, string>>({});
  const [endpointSpecs, setEndpointSpecs] = useState<AppointmentEndpointSpec[]>([]);
  const [envFilePath, setEnvFilePath] = useState(".env");
  const [endpointsDirty, setEndpointsDirty] = useState(false);
  const [savingEndpoints, setSavingEndpoints] = useState(false);
  const [baseUrlDraft, setBaseUrlDraft] = useState("");

  const extractOrigin = (urlStr: string): string => {
    try {
      const parsed = new URL(urlStr.trim());
      if (parsed.protocol === "http:" || parsed.protocol === "https:") {
        return parsed.origin;
      }
    } catch {
      // ignore invalid URL
    }
    return "";
  };

  const loadConfig = useCallback(async () => {
    setLoading(true);
    setStatusBanner(null);
    try {
      const [res, epRes] = await Promise.all([fetchLedgerConfig(), fetchLedgerEndpoints()]);
      setConfig(res.config);
      setFilePath(res.file_path);
      setActiveEnvPersona(res.active_persona);
      setRawJsonText(JSON.stringify(res.config, null, 2));
      setRawJsonError(null);
      setDirty(false);

      setEndpoints(epRes.endpoints);
      setEndpointSpecs(epRes.specs);
      setEnvFilePath(epRes.env_file);
      setEndpointsDirty(false);
      const firstUrl = Object.values(epRes.endpoints).find((u) => Boolean(u && u.trim())) || "";
      setBaseUrlDraft(extractOrigin(firstUrl) || "http://127.0.0.1:5678");

      const personaKeys = Object.keys(res.config.personas || {});
      setSelectedPersona((prev) => {
        if (prev && res.config.personas[prev]) return prev;
        if (res.active_persona && res.config.personas[res.active_persona]) return res.active_persona;
        return personaKeys[0] || "RECEPTIONIST";
      });
    } catch (err) {
      if (err instanceof Error && err.message === "UNAUTHORIZED") {
        onUnauthenticated();
        onNavigate("/login");
        return;
      }
      setStatusBanner({
        kind: "error",
        text: err instanceof Error ? err.message : "Failed to load ledger configuration",
      });
    } finally {
      setLoading(false);
    }
  }, [onNavigate, onUnauthenticated]);

  useEffect(() => {
    void loadConfig();
  }, [loadConfig]);

  const mutateConfig = useCallback((updater: (prev: StatesConfigDocument) => StatesConfigDocument) => {
    setConfig((prev) => {
      if (!prev) return prev;
      const next = updater(prev);
      setRawJsonText(JSON.stringify(next, null, 2));
      setRawJsonError(null);
      setDirty(true);
      return next;
    });
  }, []);

  const isEndpointUrlValid = (val: string): boolean => {
    const trimmed = val.trim();
    if (!trimmed) return true;
    try {
      const parsed = new URL(trimmed);
      return (parsed.protocol === "http:" || parsed.protocol === "https:") && Boolean(parsed.host);
    } catch {
      return false;
    }
  };

  const handleSaveEndpoints = async () => {
    const invalidSpec = endpointSpecs.find((s) => !isEndpointUrlValid(endpoints[s.key] || ""));
    if (invalidSpec) {
      setStatusBanner({
        kind: "error",
        text: `${invalidSpec.key} must be a valid http:// or https:// URL (or empty to disable).`,
      });
      return;
    }
    setSavingEndpoints(true);
    setStatusBanner(null);
    try {
      const epRes = await saveLedgerEndpoints(endpoints);
      setEndpoints(epRes.endpoints);
      setEndpointSpecs(epRes.specs);
      setEnvFilePath(epRes.env_file);
      setEndpointsDirty(false);
      setStatusBanner({
        kind: "success",
        text: "Updated appointment webhook URLs in .env — hot-reloaded live AI immediately.",
      });
    } catch (err) {
      if (err instanceof Error && err.message === "UNAUTHORIZED") {
        onUnauthenticated();
        onNavigate("/login");
        return;
      }
      setStatusBanner({
        kind: "error",
        text: err instanceof Error ? err.message : "Failed to update appointment URLs in .env",
      });
    } finally {
      setSavingEndpoints(false);
    }
  };

  const handleApplyBaseUrlToAll = () => {
    const cleanedBase = baseUrlDraft.trim().replace(/\/+$/, "");
    if (!cleanedBase || !isEndpointUrlValid(cleanedBase)) {
      setStatusBanner({
        kind: "error",
        text: "Enter a valid base URL starting with http:// or https:// (e.g. http://192.168.1.8:5678).",
      });
      return;
    }
    const nextEndpoints: Record<string, string> = {};
    for (const spec of endpointSpecs) {
      const current = (endpoints[spec.key] || "").trim();
      let pathSuffix = spec.default_path;
      if (current) {
        try {
          const parsed = new URL(current);
          if (parsed.pathname && parsed.pathname !== "/") {
            pathSuffix = `${parsed.pathname}${parsed.search}`;
          }
        } catch {
          // fall back to spec.default_path
        }
      }
      nextEndpoints[spec.key] = `${cleanedBase}${pathSuffix.startsWith("/") ? pathSuffix : `/${pathSuffix}`}`;
    }
    setEndpoints(nextEndpoints);
    setEndpointsDirty(true);
    setStatusBanner(null);
  };

  const handleSave = async (overrideDoc?: StatesConfigDocument) => {
    const docToSave = overrideDoc || config;
    if (!docToSave) return;
    const shouldSaveStates = Boolean(overrideDoc) || dirty || !endpointsDirty;
    const shouldSaveEndpoints = !overrideDoc && endpointsDirty;

    if (shouldSaveEndpoints) {
      const invalidSpec = endpointSpecs.find((s) => !isEndpointUrlValid(endpoints[s.key] || ""));
      if (invalidSpec) {
        setStatusBanner({
          kind: "error",
          text: `${invalidSpec.key} must be a valid http:// or https:// URL (or empty to disable).`,
        });
        return;
      }
    }

    setSaving(true);
    setStatusBanner(null);
    try {
      if (shouldSaveStates) {
        const res = await saveLedgerConfig(docToSave);
        setConfig(res.config);
        setRawJsonText(JSON.stringify(res.config, null, 2));
        setDirty(false);
      }
      if (shouldSaveEndpoints) {
        const epRes = await saveLedgerEndpoints(endpoints);
        setEndpoints(epRes.endpoints);
        setEndpointSpecs(epRes.specs);
        setEnvFilePath(epRes.env_file);
        setEndpointsDirty(false);
      }
      const msg =
        shouldSaveStates && shouldSaveEndpoints
          ? "Saved states_config.json and updated appointment URLs in .env — hot-reloaded live AI."
          : shouldSaveEndpoints
            ? "Updated appointment webhook URLs in .env — hot-reloaded live AI immediately."
            : "Saved persistently to states_config.json and hot-reloaded live AI.";
      setStatusBanner({ kind: "success", text: msg });
    } catch (err) {
      if (err instanceof Error && err.message === "UNAUTHORIZED") {
        onUnauthenticated();
        onNavigate("/login");
        return;
      }
      setStatusBanner({
        kind: "error",
        text: err instanceof Error ? err.message : "Failed to save changes",
      });
    } finally {
      setSaving(false);
    }
  };

  const handleSignOut = async () => {
    await ledgerLogout();
    onUnauthenticated();
    onNavigate("/login");
  };

  const personaNames = useMemo(() => Object.keys(config?.personas || {}), [config]);
  const currentPersona: PersonaConfigEntry | null =
    config && selectedPersona ? config.personas[selectedPersona] || null : null;

  const filteredStates = useMemo(() => {
    if (!currentPersona) return [];
    const q = searchQuery.trim().toLowerCase();
    return Object.entries(currentPersona.states || {}).filter(([name, st]) => {
      if (intentFilter !== "all" && st.intent !== intentFilter) return false;
      if (!q) return true;
      return (
        name.toLowerCase().includes(q) ||
        (st.description || "").toLowerCase().includes(q) ||
        (st.decision || "").toLowerCase().includes(q) ||
        (st.keywords || []).some((k) => k.toLowerCase().includes(q)) ||
        (st.templates || []).some((t) => t.toLowerCase().includes(q))
      );
    });
  }, [currentPersona, searchQuery, intentFilter]);

  const filteredDoctors = useMemo(() => {
    const docs = currentPersona?.doctors || [];
    const q = searchQuery.trim().toLowerCase();
    return docs
      .map((d, idx) => ({ doc: d, idx }))
      .filter(({ doc }) => {
        const isAvail = doc.available !== false;
        if (availabilityFilter === "available" && !isAvail) return false;
        if (availabilityFilter === "unavailable" && isAvail) return false;
        if (!q) return true;
        return (
          doc.name.toLowerCase().includes(q) ||
          doc.department.toLowerCase().includes(q) ||
          (doc.available_timing || "").toLowerCase().includes(q) ||
          doc.aliases.some((a) => a.toLowerCase().includes(q)) ||
          doc.specialty_keywords.some((k) => k.toLowerCase().includes(q))
        );
      });
  }, [currentPersona, searchQuery, availabilityFilter]);

  /* --- State Drawer Handlers --- */
  const openEditState = (name: string, st: StateEntry) => {
    setEditingState({
      originalName: name,
      name,
      data: {
        description: st.description || "",
        intent: st.intent || "keep",
        decision: st.decision || "keep",
        priority: Number.isFinite(st.priority) ? st.priority : 30,
        keywords: [...(st.keywords || [])],
        negative_keywords: [...(st.negative_keywords || [])],
        patterns: [...(st.patterns || [])],
        tool: st.tool || null,
        next_states: [...(st.next_states || [])],
        llm_context: st.llm_context || "",
        templates: [...(st.templates || [])],
      },
    });
  };

  const openNewState = () => {
    setEditingState({
      originalName: null,
      name: "",
      data: { ...DEFAULT_NEW_STATE, keywords: [], negative_keywords: [], patterns: [], next_states: [], templates: [""] },
    });
  };

  const commitStateDrawer = () => {
    if (!editingState || !currentPersona) return;
    const trimmedName = editingState.name.trim();
    if (!trimmedName) {
      setStatusBanner({ kind: "error", text: "State name cannot be empty." });
      return;
    }
    if (
      editingState.originalName !== trimmedName &&
      Object.prototype.hasOwnProperty.call(currentPersona.states, trimmedName)
    ) {
      setStatusBanner({ kind: "error", text: `State "${trimmedName}" already exists in ${selectedPersona}.` });
      return;
    }

    const cleanedState: StateEntry = {
      description: editingState.data.description.trim(),
      intent: editingState.data.intent.trim() || "keep",
      decision: editingState.data.decision.trim() || "keep",
      priority: Number(editingState.data.priority) || 30,
      keywords: editingState.data.keywords.map((s) => s.trim()).filter(Boolean),
      negative_keywords: (editingState.data.negative_keywords || []).map((s) => s.trim()).filter(Boolean),
      patterns: (editingState.data.patterns || []).map((s) => s.trim()).filter(Boolean),
      tool: editingState.data.tool?.trim() || null,
      next_states: (editingState.data.next_states || []).map((s) => s.trim()).filter(Boolean),
      llm_context: editingState.data.llm_context.trim(),
      templates: editingState.data.templates.map((s) => s.trim()).filter(Boolean),
    };

    mutateConfig((prev) => {
      const p = prev.personas[selectedPersona];
      const nextStates: Record<string, StateEntry> = {};
      if (editingState.originalName === null) {
        Object.assign(nextStates, p.states, { [trimmedName]: cleanedState });
      } else {
        for (const [k, v] of Object.entries(p.states)) {
          if (k === editingState.originalName) {
            nextStates[trimmedName] = cleanedState;
          } else {
            nextStates[k] = v;
          }
        }
      }
      return {
        ...prev,
        personas: {
          ...prev.personas,
          [selectedPersona]: { ...p, states: nextStates },
        },
      };
    });
    setEditingState(null);
    setStatusBanner(null);
  };

  const deleteState = (stateName: string) => {
    if (!window.confirm(`Delete state "${stateName}" from ${selectedPersona}?`)) return;
    mutateConfig((prev) => {
      const p = prev.personas[selectedPersona];
      const nextStates = { ...p.states };
      delete nextStates[stateName];
      return {
        ...prev,
        personas: {
          ...prev.personas,
          [selectedPersona]: { ...p, states: nextStates },
        },
      };
    });
    if (editingState?.originalName === stateName) {
      setEditingState(null);
    }
  };

  const duplicateState = (stateName: string, st: StateEntry) => {
    let copyName = `${stateName} Copy`;
    let n = 2;
    while (currentPersona && Object.prototype.hasOwnProperty.call(currentPersona.states, copyName)) {
      copyName = `${stateName} Copy ${n++}`;
    }
    openEditState(copyName, st);
    setEditingState((prev) => (prev ? { ...prev, originalName: null, name: copyName } : null));
  };

  /* --- Doctor Drawer Handlers --- */
  const openEditDoctor = (index: number, doc: DoctorEntry) => {
    setEditingDoctor({
      index,
      data: {
        name: doc.name,
        department: doc.department,
        available: doc.available !== false,
        available_timing: doc.available_timing || "9:00 AM - 5:00 PM",
        aliases: [...(doc.aliases || [])],
        specialty_keywords: [...(doc.specialty_keywords || [])],
      },
    });
  };

  const openNewDoctor = () => {
    setEditingDoctor({
      index: null,
      data: { ...DEFAULT_NEW_DOCTOR, aliases: [], specialty_keywords: [] },
    });
  };

  const toggleDoctorAvailability = (index: number) => {
    mutateConfig((prev) => {
      const p = prev.personas[selectedPersona];
      const docs = [...(p.doctors || [])];
      if (!docs[index]) return prev;
      docs[index] = {
        ...docs[index],
        available: docs[index].available === false ? true : false,
      };
      return {
        ...prev,
        personas: {
          ...prev.personas,
          [selectedPersona]: { ...p, doctors: docs },
        },
      };
    });
  };

  const commitDoctorDrawer = () => {
    if (!editingDoctor || !currentPersona) return;
    const cleanName = editingDoctor.data.name.trim();
    const cleanDept = editingDoctor.data.department.trim() || "General Consultation";
    const cleanTiming = (editingDoctor.data.available_timing || "").trim() || "9:00 AM - 5:00 PM";
    if (!cleanName) {
      setStatusBanner({ kind: "error", text: "Doctor name cannot be empty." });
      return;
    }
    const cleanDoc: DoctorEntry = {
      name: cleanName,
      department: cleanDept,
      available: editingDoctor.data.available !== false,
      available_timing: cleanTiming,
      aliases: editingDoctor.data.aliases.map((s) => s.trim()).filter(Boolean),
      specialty_keywords: editingDoctor.data.specialty_keywords.map((s) => s.trim()).filter(Boolean),
    };
    mutateConfig((prev) => {
      const p = prev.personas[selectedPersona];
      const docs = [...(p.doctors || [])];
      if (editingDoctor.index === null) {
        docs.push(cleanDoc);
      } else {
        docs[editingDoctor.index] = cleanDoc;
      }
      return {
        ...prev,
        personas: {
          ...prev.personas,
          [selectedPersona]: { ...p, doctors: docs },
        },
      };
    });
    setEditingDoctor(null);
    setStatusBanner(null);
  };

  const deleteDoctor = (index: number, name: string) => {
    if (!window.confirm(`Remove "${name}" from ${selectedPersona} doctors roster?`)) return;
    mutateConfig((prev) => {
      const p = prev.personas[selectedPersona];
      const docs = (p.doctors || []).filter((_, i) => i !== index);
      return {
        ...prev,
        personas: {
          ...prev.personas,
          [selectedPersona]: { ...p, doctors: docs },
        },
      };
    });
    if (editingDoctor?.index === index) {
      setEditingDoctor(null);
    }
  };

  /* --- Persona Management --- */
  const handleCreatePersona = () => {
    if (!config) return;
    const key = newPersonaKey.trim().toUpperCase().replace(/[^A-Z0-9_]/g, "_");
    if (!key) {
      setStatusBanner({ kind: "error", text: "Persona ID cannot be empty (e.g. PHARMACY_DESK)." });
      return;
    }
    if (config.personas[key]) {
      setStatusBanner({ kind: "error", text: `Persona "${key}" already exists.` });
      return;
    }
    const entry: PersonaConfigEntry = {
      display_name: newPersonaDisplay.trim() || key.replace(/_/g, " "),
      mode: newPersonaMode,
      role_summary: "Friendly Tamil/Tanglish voice assistant.",
      use_llm_nlu_fallback: false,
      direct_tool_execution: newPersonaMode === "state_machine",
      states: {
        Greeting: {
          description: "Initial greeting for callers.",
          intent: "keep",
          decision: "keep",
          priority: 40,
          keywords: ["வணக்கம்", "ஹலோ", "hello", "hi"],
          llm_context: "Greet the caller warmly and ask how you can help.",
          templates: ["வணக்கம்! சொல்லுங்க, எப்படி help பண்ணலாம்?"],
        },
      },
      doctors: [],
    };
    mutateConfig((prev) => ({
      ...prev,
      personas: { ...prev.personas, [key]: entry },
    }));
    setSelectedPersona(key);
    setAddingPersona(false);
    setNewPersonaKey("");
    setNewPersonaDisplay("");
  };

  const handleDeletePersona = (key: string) => {
    if (!config || personaNames.length <= 1) {
      setStatusBanner({ kind: "error", text: "At least one persona must remain in states_config.json." });
      return;
    }
    if (!window.confirm(`Delete entire persona "${key}" and all its states?`)) return;
    const remaining = personaNames.filter((p) => p !== key);
    mutateConfig((prev) => {
      const nextPersonas = { ...prev.personas };
      delete nextPersonas[key];
      const nextDefault = prev.default_persona === key ? remaining[0] : prev.default_persona;
      return { ...prev, default_persona: nextDefault, personas: nextPersonas };
    });
    setSelectedPersona(remaining[0]);
  };

  const handleApplyRawJson = (saveImmediately: boolean) => {
    try {
      const parsed = JSON.parse(rawJsonText) as StatesConfigDocument;
      if (!parsed || typeof parsed !== "object" || !parsed.personas) {
        throw new Error("JSON must contain a top-level `personas` object.");
      }
      setRawJsonError(null);
      setConfig(parsed);
      setDirty(true);
      if (saveImmediately) {
        void handleSave(parsed);
      } else {
        setStatusBanner({ kind: "success", text: "Applied Raw JSON changes into visual editor. Click Save Changes to persist." });
      }
    } catch (err) {
      setRawJsonError(err instanceof Error ? err.message : "Invalid JSON syntax.");
    }
  };

  const intentBadgeClass = (intent: string) => {
    switch (intent) {
      case "book":
        return "cp-pill-booked";
      case "reschedule":
        return "cp-pill-rescheduled";
      case "cancel":
        return "cp-pill-cancelled";
      case "revoke":
        return "cp-pill-warning";
      case "chat":
        return "cp-pill-primary";
      default:
        return "cp-pill-neutral";
    }
  };

  const totalDoctors = currentPersona?.doctors?.length || 0;
  const availableDoctorsCount = (currentPersona?.doctors || []).filter((d) => d.available !== false).length;
  const totalStates = Object.keys(currentPersona?.states || {}).length;
  const totalAliases = Object.keys(config?.persona_aliases || {}).length;
  const configuredEndpointsCount = endpointSpecs.filter((s) => Boolean((endpoints[s.key] || "").trim())).length;
  const hasAnyUnsavedChanges = dirty || endpointsDirty;

  return (
    <div className="ledger-page">
      {/* Top Clinical Utility Header matching reference.html */}
      <header className="cp-header">
        <div className="cp-header-inner">
          <div className="cp-brand">
            <svg className="cp-brand-icon" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
              <path d="M12 2a2 2 0 0 1 2 2v4.536l3.928-2.268a2 2 0 1 1 2 3.464L16 12l3.928 2.268a2 2 0 1 1-2 3.464L14 15.464V20a2 2 0 1 1-4 0v-4.536l-3.928 2.268a2 2 0 1 1-2-3.464L8 12 4.072 9.732a2 2 0 1 1 2-3.464L10 8.536V4a2 2 0 0 1 2-2z" />
            </svg>
            <span className="cp-brand-title">State Ledger</span>
            <span className={`cp-pill hide-sm ${hasAnyUnsavedChanges ? "cp-pill-warning" : "cp-pill-booked"}`}>
              <span className="cp-pill-dot" aria-hidden="true" />
              <span>{hasAnyUnsavedChanges ? "Unsaved Changes" : "Live Sync"}</span>
            </span>
          </div>

          <div className="cp-header-actions">
            <button
              type="button"
              className="cp-btn cp-btn-subtle hide-sm"
              onClick={() => onNavigate("/")}
            >
              <ArrowLeft size={15} />
              <span>Voice Desk</span>
            </button>

            <button
              type="button"
              className="cp-btn cp-btn-subtle"
              onClick={() => void loadConfig()}
              disabled={loading || saving}
              title="Reload states_config.json from disk"
            >
              <RefreshCw size={15} className={loading ? "spin" : ""} />
              <span className="hide-sm">Reload</span>
            </button>

            <button
              type="button"
              className="cp-btn cp-btn-primary"
              onClick={() => void handleSave()}
              disabled={saving || loading || !config}
            >
              {saving ? <Loader2 size={15} className="spin" /> : <Save size={15} />}
              <span>{saving ? "Saving..." : "Save Changes"}</span>
            </button>

            <button
              type="button"
              className="cp-btn cp-btn-secondary"
              onClick={() => void handleSignOut()}
              title="Sign out of State Ledger"
            >
              <LogOut size={15} />
              <span className="hide-sm">Sign out</span>
            </button>
          </div>
        </div>
      </header>

      <main className="ledger-main">
        {/* Page Headline */}
        <section className="ledger-title-row">
          <div>
            <div className="voice-eyebrow">
              <GitBranch size={14} />
              <span>NLP State Machine &amp; Persona Configuration</span>
            </div>
            <h1 className="ledger-h1">States &amp; Roster Ledger</h1>
          </div>
          <div className="ledger-filepath" title="Persistent config file on disk">
            {filePath} · Active .env: {activeEnvPersona}
          </div>
        </section>

        {/* Status Toast / Alert */}
        {statusBanner && (
          <div
            className={statusBanner.kind === "success" ? "cp-alert-success" : "cp-alert-error"}
            role="status"
            style={{ justifyContent: "space-between" }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              {statusBanner.kind === "success" ? <CheckCircle2 size={18} /> : <AlertCircle size={18} />}
              <span>{statusBanner.text}</span>
            </div>
            <button
              type="button"
              className="cp-btn-icon"
              onClick={() => setStatusBanner(null)}
              aria-label="Dismiss notification"
            >
              <X size={15} />
            </button>
          </div>
        )}

        {loading || !config ? (
          <section className="cp-card" style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <Loader2 size={18} className="spin" style={{ color: "var(--primary)" }} />
            <span style={{ fontSize: 14, color: "var(--on-surface-variant)" }}>
              Loading states_config.json...
            </span>
          </section>
        ) : (
          <>
            {/* 4-Card KPI Summary Strip (matching reference.html) */}
            <section className="kpi-grid" aria-label="Configuration summary">
              <div className="kpi-card">
                <div className="kpi-card-head">
                  <span>Configured Personas</span>
                  <Users size={18} style={{ color: "var(--primary)" }} />
                </div>
                <div className="kpi-card-val-row">
                  <span className="kpi-card-num">{personaNames.length}</span>
                  <span className="kpi-card-sub">default: {config.default_persona}</span>
                </div>
              </div>

              <div className="kpi-card">
                <div className="kpi-card-head">
                  <span>States ({selectedPersona})</span>
                  <Layers size={18} style={{ color: "var(--booked)" }} />
                </div>
                <div className="kpi-card-val-row">
                  <span className="kpi-card-num" style={{ color: "var(--booked)" }}>{totalStates}</span>
                  <span className="kpi-card-sub">{currentPersona?.mode}</span>
                </div>
              </div>

              <div className="kpi-card">
                <div className="kpi-card-head">
                  <span>Doctors Roster</span>
                  <Stethoscope size={18} style={{ color: "var(--rescheduled)" }} />
                </div>
                <div className="kpi-card-val-row">
                  <span className="kpi-card-num" style={{ color: "var(--rescheduled)" }}>
                    {availableDoctorsCount}/{totalDoctors}
                  </span>
                  <span className="kpi-card-sub">available in {selectedPersona}</span>
                </div>
              </div>

              <div className="kpi-card">
                <div className="kpi-card-head">
                  <span>Persona Aliases</span>
                  <Settings2 size={18} style={{ color: "var(--warning)" }} />
                </div>
                <div className="kpi-card-val-row">
                  <span className="kpi-card-num" style={{ color: "var(--warning)" }}>{totalAliases}</span>
                  <span className="kpi-card-sub">v{config.version}</span>
                </div>
              </div>
            </section>

            {/* Persona Selector + Section Tabs + Search Toolbar */}
            <section className="cp-card ledger-toolbar">
              <div className="ledger-toolbar-row">
                {/* Persona Pills */}
                <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                  <span className="cp-label">Persona:</span>
                  <div className="pill-group" role="tablist" aria-label="Select persona">
                    {personaNames.map((pname) => (
                      <button
                        key={pname}
                        type="button"
                        role="tab"
                        aria-selected={selectedPersona === pname}
                        className={`pill-tab ${selectedPersona === pname ? "active" : ""}`}
                        onClick={() => {
                          setSelectedPersona(pname);
                          setSearchQuery("");
                        }}
                      >
                        <span>{pname}</span>
                        <span className="pill-count">
                          {Object.keys(config.personas[pname]?.states || {}).length}
                        </span>
                      </button>
                    ))}
                  </div>
                  <button
                    type="button"
                    className="cp-btn cp-btn-secondary"
                    onClick={() => setAddingPersona((v) => !v)}
                  >
                    <Plus size={14} />
                    <span>New Persona</span>
                  </button>
                </div>

                {/* Section Tabs */}
                <div className="pill-group" role="tablist" aria-label="Ledger sections">
                  <button
                    type="button"
                    className={`pill-tab ${activeTab === "states" ? "active" : ""}`}
                    onClick={() => setActiveTab("states")}
                  >
                    <Layers size={14} />
                    <span>States</span>
                  </button>
                  <button
                    type="button"
                    className={`pill-tab ${activeTab === "doctors" ? "active" : ""}`}
                    onClick={() => setActiveTab("doctors")}
                  >
                    <Stethoscope size={14} />
                    <span>Doctors ({totalDoctors})</span>
                  </button>
                  <button
                    type="button"
                    className={`pill-tab ${activeTab === "endpoints" ? "active" : ""}`}
                    onClick={() => setActiveTab("endpoints")}
                  >
                    <Link2 size={14} />
                    <span>Appointment URLs ({configuredEndpointsCount}/{endpointSpecs.length || 5})</span>
                  </button>
                  <button
                    type="button"
                    className={`pill-tab ${activeTab === "settings" ? "active" : ""}`}
                    onClick={() => setActiveTab("settings")}
                  >
                    <Settings2 size={14} />
                    <span>Persona &amp; Global</span>
                  </button>
                  <button
                    type="button"
                    className={`pill-tab ${activeTab === "json" ? "active" : ""}`}
                    onClick={() => {
                      setRawJsonText(JSON.stringify(config, null, 2));
                      setRawJsonError(null);
                      setActiveTab("json");
                    }}
                  >
                    <Code2 size={14} />
                    <span>Raw JSON</span>
                  </button>
                </div>
              </div>

              {/* Inline New Persona creator */}
              {addingPersona && (
                <div
                  style={{
                    paddingTop: 14,
                    borderTop: "1px solid var(--outline-variant)",
                    display: "flex",
                    flexWrap: "wrap",
                    gap: 10,
                    alignItems: "flex-end",
                  }}
                >
                  <label className="cp-field" style={{ flex: "1 1 180px" }}>
                    <span className="cp-label">Persona ID (UPPERCASE)</span>
                    <input
                      type="text"
                      className="cp-input mono-text"
                      placeholder="e.g. PHARMACY_DESK"
                      value={newPersonaKey}
                      onChange={(e) => setNewPersonaKey(e.target.value)}
                    />
                  </label>
                  <label className="cp-field" style={{ flex: "1 1 220px" }}>
                    <span className="cp-label">Display Name</span>
                    <input
                      type="text"
                      className="cp-input"
                      placeholder="e.g. Pharmacy Desk Assistant"
                      value={newPersonaDisplay}
                      onChange={(e) => setNewPersonaDisplay(e.target.value)}
                    />
                  </label>
                  <label className="cp-field" style={{ flex: "0 1 190px" }}>
                    <span className="cp-label">Routing Mode</span>
                    <select
                      className="cp-select"
                      value={newPersonaMode}
                      onChange={(e) =>
                        setNewPersonaMode(e.target.value as "state_machine" | "conversational_nlp")
                      }
                    >
                      <option value="conversational_nlp">conversational_nlp</option>
                      <option value="state_machine">state_machine</option>
                    </select>
                  </label>
                  <button type="button" className="cp-btn cp-btn-primary" onClick={handleCreatePersona}>
                    <Plus size={14} />
                    <span>Create Persona</span>
                  </button>
                  <button type="button" className="cp-btn cp-btn-secondary" onClick={() => setAddingPersona(false)}>
                    Cancel
                  </button>
                </div>
              )}

              {/* Search & Filter Row for States / Doctors tabs */}
              {(activeTab === "states" || activeTab === "doctors") && (
                <div
                  className="ledger-toolbar-row"
                  style={{ paddingTop: 12, borderTop: "1px solid var(--outline-variant)" }}
                >
                  <div className="cp-input-wrap" style={{ flex: "1 1 280px", maxWidth: 420 }}>
                    <Search size={16} className="cp-input-left-icon" aria-hidden="true" />
                    <input
                      type="search"
                      className="cp-input cp-input-with-icon"
                      placeholder={
                        activeTab === "states"
                          ? "Search state name, keywords, Tamil templates..."
                          : "Search doctor name, department, aliases..."
                      }
                      value={searchQuery}
                      onChange={(e) => setSearchQuery(e.target.value)}
                    />
                  </div>

                  <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
                    {activeTab === "states" ? (
                      <select
                        className="cp-select"
                        style={{ width: "auto" }}
                        value={intentFilter}
                        onChange={(e) => setIntentFilter(e.target.value)}
                        aria-label="Filter states by intent"
                      >
                        <option value="all">All Intents</option>
                        {INTENT_OPTIONS.map((opt) => (
                          <option key={opt} value={opt}>
                            intent: {opt}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <select
                        className="cp-select"
                        style={{ width: "auto" }}
                        value={availabilityFilter}
                        onChange={(e) =>
                          setAvailabilityFilter(e.target.value as "all" | "available" | "unavailable")
                        }
                        aria-label="Filter doctors by availability"
                      >
                        <option value="all">All Doctors ({totalDoctors})</option>
                        <option value="available">Available ({availableDoctorsCount})</option>
                        <option value="unavailable">Unavailable ({totalDoctors - availableDoctorsCount})</option>
                      </select>
                    )}

                    {activeTab === "states" ? (
                      <button type="button" className="cp-btn cp-btn-primary" onClick={openNewState}>
                        <Plus size={15} />
                        <span>Add State</span>
                      </button>
                    ) : (
                      <button type="button" className="cp-btn cp-btn-primary" onClick={openNewDoctor}>
                        <Plus size={15} />
                        <span>Add Doctor</span>
                      </button>
                    )}
                  </div>
                </div>
              )}
            </section>

            {/* ================= TAB 1: STATES TABLE ================= */}
            {activeTab === "states" && currentPersona && (
              <section className="cp-table-card">
                <div className="cp-table-wrap">
                  <table className="cp-table">
                    <thead>
                      <tr>
                        <th>State Name</th>
                        <th>Intent</th>
                        <th>Decision / Tool</th>
                        <th>Priority</th>
                        <th>Keywords</th>
                        <th>Templates</th>
                        <th style={{ textAlign: "right" }}>Actions</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredStates.length === 0 ? (
                        <tr>
                          <td colSpan={7} style={{ textAlign: "center", padding: 32, color: "var(--on-surface-variant)" }}>
                            No states match your search. Click <strong>Add State</strong> to create one.
                          </td>
                        </tr>
                      ) : (
                        filteredStates.map(([sname, st]) => (
                          <tr
                            key={sname}
                            className="clickable"
                            onClick={() => openEditState(sname, st)}
                          >
                            <td>
                              <div style={{ fontWeight: 600 }}>{sname}</div>
                              {st.description && (
                                <div className="truncate-cell" style={{ fontSize: 12, color: "var(--on-surface-variant)", marginTop: 2 }}>
                                  {st.description}
                                </div>
                              )}
                            </td>
                            <td>
                              <span className={`cp-pill ${intentBadgeClass(st.intent)}`}>{st.intent}</span>
                            </td>
                            <td>
                              <span className="mono-text">{st.decision}</span>
                              {st.tool && (
                                <div style={{ marginTop: 4 }}>
                                  <span className="cp-pill cp-pill-primary mono-text">{st.tool}</span>
                                </div>
                              )}
                            </td>
                            <td className="mono-text">{st.priority}</td>
                            <td className="mono-text">{(st.keywords || []).length}</td>
                            <td>
                              <div className="truncate-cell" style={{ maxWidth: 280, fontSize: 12.5 }}>
                                {(st.templates || []).length > 0 ? (
                                  st.templates[0]
                                ) : (
                                  <span style={{ color: "var(--outline)" }}>LLM generated</span>
                                )}
                              </div>
                            </td>
                            <td style={{ textAlign: "right", whiteSpace: "nowrap" }} onClick={(e) => e.stopPropagation()}>
                              <button
                                type="button"
                                className="cp-btn-icon"
                                title="Edit state"
                                onClick={() => openEditState(sname, st)}
                              >
                                <Edit3 size={15} />
                              </button>
                              <button
                                type="button"
                                className="cp-btn-icon"
                                title="Duplicate state"
                                onClick={() => duplicateState(sname, st)}
                              >
                                <Copy size={15} />
                              </button>
                              <button
                                type="button"
                                className="cp-btn-icon"
                                title="Delete state"
                                onClick={() => deleteState(sname)}
                              >
                                <Trash2 size={15} />
                              </button>
                            </td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>
              </section>
            )}

            {/* ================= TAB 2: DOCTORS ROSTER ================= */}
            {activeTab === "doctors" && currentPersona && (
              <section className="cp-table-card">
                <div className="cp-table-wrap">
                  <table className="cp-table">
                    <thead>
                      <tr>
                        <th>Doctor Name</th>
                        <th>Consulting Field / Department</th>
                        <th>Availability</th>
                        <th>Available Timing</th>
                        <th>Specialty Keywords</th>
                        <th style={{ textAlign: "right" }}>Actions</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredDoctors.length === 0 ? (
                        <tr>
                          <td colSpan={6} style={{ textAlign: "center", padding: 32, color: "var(--on-surface-variant)" }}>
                            No doctors match this filter in {selectedPersona}. Click <strong>Add Doctor</strong> to add specialists.
                          </td>
                        </tr>
                      ) : (
                        filteredDoctors.map(({ doc, idx }) => {
                          const isAvail = doc.available !== false;
                          return (
                            <tr
                              key={`${doc.name}-${idx}`}
                              className="clickable"
                              onClick={() => openEditDoctor(idx, doc)}
                            >
                              <td style={{ fontWeight: 600 }}>{doc.name}</td>
                              <td>
                                <span className="cp-pill cp-pill-primary">{doc.department}</span>
                              </td>
                              <td onClick={(e) => e.stopPropagation()}>
                                <button
                                  type="button"
                                  className={`cp-pill ${isAvail ? "cp-pill-booked" : "cp-pill-cancelled"}`}
                                  style={{ cursor: "pointer", border: "none" }}
                                  onClick={() => toggleDoctorAvailability(idx)}
                                  title="Click to toggle doctor availability"
                                >
                                  <span
                                    className="cp-pill-dot"
                                    style={{ background: isAvail ? "var(--booked)" : "var(--cancelled)" }}
                                    aria-hidden="true"
                                  />
                                  <span>{isAvail ? "Available" : "Unavailable"}</span>
                                </button>
                              </td>
                              <td>
                                <span
                                  className="cp-pill cp-pill-neutral mono-text"
                                  style={{ display: "inline-flex", alignItems: "center", gap: 5 }}
                                >
                                  <Clock size={12} aria-hidden="true" />
                                  <span>{doc.available_timing || "9:00 AM - 5:00 PM"}</span>
                                </span>
                              </td>
                              <td>
                                <div className="truncate-cell" style={{ maxWidth: 240, fontSize: 12, color: "var(--on-surface-variant)" }}>
                                  {doc.specialty_keywords.slice(0, 5).join(", ") || "—"}
                                  {doc.specialty_keywords.length > 5 ? ` (+${doc.specialty_keywords.length - 5})` : ""}
                                </div>
                              </td>
                              <td style={{ textAlign: "right", whiteSpace: "nowrap" }} onClick={(e) => e.stopPropagation()}>
                                <button
                                  type="button"
                                  className="cp-btn-icon"
                                  title="Edit doctor"
                                  onClick={() => openEditDoctor(idx, doc)}
                                >
                                  <Edit3 size={15} />
                                </button>
                                <button
                                  type="button"
                                  className="cp-btn-icon"
                                  title="Delete doctor"
                                  onClick={() => deleteDoctor(idx, doc.name)}
                                >
                                  <Trash2 size={15} />
                                </button>
                              </td>
                            </tr>
                          );
                        })
                      )}
                    </tbody>
                  </table>
                </div>
              </section>
            )}

            {/* ================= TAB 3: APPOINTMENT WEBHOOK ENDPOINTS (.env) ================= */}
            {activeTab === "endpoints" && (
              <section className="cp-card" style={{ display: "flex", flexDirection: "column", gap: 18 }}>
                <div className="ledger-toolbar-row" style={{ alignItems: "flex-start" }}>
                  <div>
                    <h2 style={{ margin: 0, fontSize: 17, fontWeight: 600 }}>
                      Appointment Webhook Endpoints (<span className="mono-text">.env</span>)
                    </h2>
                    <div style={{ fontSize: 12, color: "var(--on-surface-variant)", marginTop: 4 }}>
                      Target file: <code className="mono-text">{envFilePath}</code> — updates are saved directly to{" "}
                      <code className="mono-text">.env</code> and hot-reloaded immediately without restarting the server.
                    </div>
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <span
                      className={`cp-pill ${
                        endpointsDirty
                          ? "cp-pill-warning"
                          : configuredEndpointsCount === endpointSpecs.length
                            ? "cp-pill-booked"
                            : "cp-pill-neutral"
                      }`}
                    >
                      <span className="cp-pill-dot" aria-hidden="true" />
                      <span>
                        {endpointsDirty
                          ? "Unsaved URL Changes"
                          : `${configuredEndpointsCount}/${endpointSpecs.length} Configured`}
                      </span>
                    </span>
                    <button
                      type="button"
                      className="cp-btn cp-btn-primary"
                      onClick={() => void handleSaveEndpoints()}
                      disabled={savingEndpoints || saving}
                    >
                      {savingEndpoints ? <Loader2 size={15} className="spin" /> : <Save size={15} />}
                      <span>{savingEndpoints ? "Updating .env..." : "Save URLs to .env"}</span>
                    </button>
                  </div>
                </div>

                {/* Quick Base Host / Origin Updater */}
                <div
                  style={{
                    padding: "12px 14px",
                    background: "var(--surface-low)",
                    borderRadius: "var(--radius-default)",
                    border: "1px solid var(--outline-variant)",
                    display: "flex",
                    flexWrap: "wrap",
                    gap: 10,
                    alignItems: "flex-end",
                  }}
                >
                  <label className="cp-field" style={{ flex: "1 1 280px", margin: 0 }}>
                    <span className="cp-label" style={{ display: "flex", alignItems: "center", gap: 6 }}>
                      <Globe size={13} />
                      <span>Quick Update Base Host / Port (updates all 5 URLs, preserving paths)</span>
                    </span>
                    <input
                      type="url"
                      className="cp-input mono-text"
                      placeholder="http://192.168.1.8:5678"
                      value={baseUrlDraft}
                      onChange={(e) => setBaseUrlDraft(e.target.value)}
                    />
                  </label>
                  <button
                    type="button"
                    className="cp-btn cp-btn-secondary"
                    onClick={handleApplyBaseUrlToAll}
                  >
                    <Link2 size={14} />
                    <span>Apply Base URL to All</span>
                  </button>
                </div>

                {/* Individual Appointment Endpoint Inputs */}
                <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                  {endpointSpecs.map((spec) => {
                    const value = endpoints[spec.key] ?? "";
                    const trimmed = value.trim();
                    const valid = isEndpointUrlValid(value);
                    return (
                      <div
                        key={spec.key}
                        style={{
                          padding: "14px 16px",
                          background: "var(--surface-lowest)",
                          borderRadius: "var(--radius-default)",
                          border: `1px solid ${!valid ? "var(--cancelled)" : "var(--outline-variant)"}`,
                          display: "flex",
                          flexDirection: "column",
                          gap: 8,
                        }}
                      >
                        <div
                          style={{
                            display: "flex",
                            alignItems: "center",
                            justifyContent: "space-between",
                            gap: 8,
                            flexWrap: "wrap",
                          }}
                        >
                          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                            <strong style={{ fontSize: 14 }}>{spec.label}</strong>
                            <span className="cp-pill cp-pill-neutral mono-text" style={{ fontSize: 11 }}>
                              {spec.key}
                            </span>
                            <span className="cp-pill cp-pill-rescheduled mono-text" style={{ fontSize: 11 }}>
                              {spec.tool_name}
                            </span>
                          </div>
                          <span
                            className={`cp-pill ${
                              !valid ? "cp-pill-cancelled" : trimmed ? "cp-pill-booked" : "cp-pill-neutral"
                            }`}
                          >
                            <span className="cp-pill-dot" aria-hidden="true" />
                            <span>{!valid ? "Invalid URL" : trimmed ? "Active" : "Empty / Disabled"}</span>
                          </span>
                        </div>

                        <div style={{ fontSize: 12, color: "var(--on-surface-variant)" }}>{spec.description}</div>

                        <input
                          type="url"
                          className="cp-input mono-text"
                          aria-label={spec.label}
                          placeholder={`http://127.0.0.1:5678${spec.default_path}`}
                          value={value}
                          onChange={(e) => {
                            const nextVal = e.target.value;
                            setEndpoints((prev) => ({ ...prev, [spec.key]: nextVal }));
                            setEndpointsDirty(true);
                          }}
                        />

                        {!valid && (
                          <div style={{ fontSize: 12, color: "var(--cancelled)" }}>
                            Enter a valid URL starting with <code>http://</code> or <code>https://</code> (or leave empty).
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>

                <div style={{ display: "flex", justifyContent: "flex-end", gap: 10, paddingTop: 4 }}>
                  <button
                    type="button"
                    className="cp-btn cp-btn-secondary"
                    onClick={() => void loadConfig()}
                    disabled={loading || savingEndpoints}
                  >
                    <RefreshCw size={14} />
                    <span>Reload from .env</span>
                  </button>
                  <button
                    type="button"
                    className="cp-btn cp-btn-primary"
                    onClick={() => void handleSaveEndpoints()}
                    disabled={savingEndpoints || saving}
                  >
                    {savingEndpoints ? <Loader2 size={15} className="spin" /> : <Save size={15} />}
                    <span>{savingEndpoints ? "Updating .env..." : "Save URLs to .env"}</span>
                  </button>
                </div>
              </section>
            )}

            {/* ================= TAB 4: PERSONA & GLOBAL SETTINGS ================= */}
            {activeTab === "settings" && currentPersona && (
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))", gap: 20 }}>
                {/* Selected Persona Settings */}
                <section className="cp-card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                    <h2 style={{ margin: 0, fontSize: 17, fontWeight: 600 }}>
                      Persona Settings — <span className="mono-text">{selectedPersona}</span>
                    </h2>
                    <button
                      type="button"
                      className="cp-btn cp-btn-danger"
                      onClick={() => handleDeletePersona(selectedPersona)}
                      disabled={personaNames.length <= 1}
                    >
                      <Trash2 size={14} />
                      <span>Delete</span>
                    </button>
                  </div>

                  <label className="cp-field">
                    <span className="cp-label">Display Name</span>
                    <input
                      type="text"
                      className="cp-input"
                      value={currentPersona.display_name}
                      onChange={(e) =>
                        mutateConfig((prev) => ({
                          ...prev,
                          personas: {
                            ...prev.personas,
                            [selectedPersona]: { ...prev.personas[selectedPersona], display_name: e.target.value },
                          },
                        }))
                      }
                    />
                  </label>

                  <label className="cp-field">
                    <span className="cp-label">Routing Mode</span>
                    <select
                      className="cp-select"
                      value={currentPersona.mode}
                      onChange={(e) =>
                        mutateConfig((prev) => ({
                          ...prev,
                          personas: {
                            ...prev.personas,
                            [selectedPersona]: {
                              ...prev.personas[selectedPersona],
                              mode: e.target.value as "state_machine" | "conversational_nlp",
                            },
                          },
                        }))
                      }
                    >
                      <option value="state_machine">state_machine (deterministic multi-slot flow)</option>
                      <option value="conversational_nlp">conversational_nlp (open conversational routing)</option>
                    </select>
                  </label>

                  <label className="cp-field">
                    <span className="cp-label">Hospital Timing (used for General Appointment confirmation)</span>
                    <input
                      type="text"
                      className="cp-input mono-text"
                      placeholder="e.g. 8:00 AM - 9:00 PM"
                      value={currentPersona.hospital_timing || "8:00 AM - 9:00 PM"}
                      onChange={(e) =>
                        mutateConfig((prev) => ({
                          ...prev,
                          personas: {
                            ...prev.personas,
                            [selectedPersona]: {
                              ...prev.personas[selectedPersona],
                              hospital_timing: e.target.value,
                            },
                          },
                        }))
                      }
                    />
                  </label>

                  <label className="cp-field">
                    <span className="cp-label">Role Summary (sent to LLM)</span>
                    <textarea
                      className="cp-textarea"
                      rows={4}
                      value={currentPersona.role_summary}
                      onChange={(e) =>
                        mutateConfig((prev) => ({
                          ...prev,
                          personas: {
                            ...prev.personas,
                            [selectedPersona]: { ...prev.personas[selectedPersona], role_summary: e.target.value },
                          },
                        }))
                      }
                    />
                  </label>

                  <label className="toggle-row">
                    <div>
                      <div style={{ fontSize: 13, fontWeight: 500 }}>Direct Tool Execution</div>
                      <div style={{ fontSize: 12, color: "var(--on-surface-variant)" }}>
                        Skip extra LLM tool-call roundtrip for verified state-machine actions
                      </div>
                    </div>
                    <input
                      type="checkbox"
                      checked={currentPersona.direct_tool_execution}
                      onChange={(e) =>
                        mutateConfig((prev) => ({
                          ...prev,
                          personas: {
                            ...prev.personas,
                            [selectedPersona]: {
                              ...prev.personas[selectedPersona],
                              direct_tool_execution: e.target.checked,
                            },
                          },
                        }))
                      }
                    />
                  </label>

                  <label className="toggle-row">
                    <div>
                      <div style={{ fontSize: 13, fontWeight: 500 }}>Use LLM NLU Fallback</div>
                      <div style={{ fontSize: 12, color: "var(--on-surface-variant)" }}>
                        Invoke LLM NLU router when local NLP confidence is ambiguous
                      </div>
                    </div>
                    <input
                      type="checkbox"
                      checked={currentPersona.use_llm_nlu_fallback}
                      onChange={(e) =>
                        mutateConfig((prev) => ({
                          ...prev,
                          personas: {
                            ...prev.personas,
                            [selectedPersona]: {
                              ...prev.personas[selectedPersona],
                              use_llm_nlu_fallback: e.target.checked,
                            },
                          },
                        }))
                      }
                    />
                  </label>
                </section>

                {/* Global Config & Persona Aliases */}
                <section className="cp-card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                  <h2 style={{ margin: 0, fontSize: 17, fontWeight: 600 }}>Global Config &amp; Persona Aliases</h2>

                  <div className="form-grid-2">
                    <label className="cp-field">
                      <span className="cp-label">Schema Version</span>
                      <input
                        type="text"
                        className="cp-input mono-text"
                        value={config.version}
                        onChange={(e) => mutateConfig((prev) => ({ ...prev, version: e.target.value }))}
                      />
                    </label>
                    <label className="cp-field">
                      <span className="cp-label">Default Persona</span>
                      <select
                        className="cp-select mono-text"
                        value={config.default_persona}
                        onChange={(e) => mutateConfig((prev) => ({ ...prev, default_persona: e.target.value }))}
                      >
                        {personaNames.map((p) => (
                          <option key={p} value={p}>
                            {p}
                          </option>
                        ))}
                      </select>
                    </label>
                  </div>

                  <div className="cp-field">
                    <span className="cp-label">Persona Aliases (alias → target persona)</span>
                    <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                      {Object.entries(config.persona_aliases || {}).map(([alias, target]) => (
                        <div
                          key={alias}
                          style={{
                            display: "flex",
                            alignItems: "center",
                            justifyContent: "space-between",
                            padding: "7px 10px",
                            background: "var(--surface-low)",
                            borderRadius: "var(--radius-default)",
                            border: "1px solid var(--outline-variant)",
                          }}
                        >
                          <span className="mono-text">
                            <strong>{alias}</strong> → {target}
                          </span>
                          <button
                            type="button"
                            className="cp-btn-icon"
                            title="Delete alias"
                            onClick={() =>
                              mutateConfig((prev) => {
                                const nextAliases = { ...prev.persona_aliases };
                                delete nextAliases[alias];
                                return { ...prev, persona_aliases: nextAliases };
                              })
                            }
                          >
                            <Trash2 size={14} />
                          </button>
                        </div>
                      ))}
                    </div>

                    <div className="chip-add-row" style={{ marginTop: 8 }}>
                      <input
                        type="text"
                        className="cp-input mono-text"
                        placeholder="Alias (e.g. REPTIONIST)"
                        value={newAliasFrom}
                        onChange={(e) => setNewAliasFrom(e.target.value)}
                      />
                      <select
                        className="cp-select mono-text"
                        value={newAliasTo || personaNames[0] || ""}
                        onChange={(e) => setNewAliasTo(e.target.value)}
                      >
                        {personaNames.map((p) => (
                          <option key={p} value={p}>
                            {p}
                          </option>
                        ))}
                      </select>
                      <button
                        type="button"
                        className="cp-btn cp-btn-secondary"
                        onClick={() => {
                          const fromKey = newAliasFrom.trim().toUpperCase();
                          const toKey = (newAliasTo || personaNames[0] || "").trim().toUpperCase();
                          if (!fromKey || !toKey) return;
                          mutateConfig((prev) => ({
                            ...prev,
                            persona_aliases: { ...prev.persona_aliases, [fromKey]: toKey },
                          }));
                          setNewAliasFrom("");
                        }}
                      >
                        <Plus size={14} />
                        <span>Add</span>
                      </button>
                    </div>
                  </div>
                </section>
              </div>
            )}

            {/* ================= TAB 4: RAW JSON EDITOR ================= */}
            {activeTab === "json" && (
              <section className="cp-card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                <div className="ledger-toolbar-row">
                  <div>
                    <h2 style={{ margin: 0, fontSize: 16, fontWeight: 600 }}>Raw states_config.json Editor</h2>
                    <div style={{ fontSize: 12, color: "var(--on-surface-variant)", marginTop: 2 }}>
                      Edit any nested property directly, validate JSON, and persist immediately to disk.
                    </div>
                  </div>
                  <div style={{ display: "flex", gap: 8 }}>
                    <button
                      type="button"
                      className="cp-btn cp-btn-secondary"
                      onClick={() => handleApplyRawJson(false)}
                    >
                      Validate &amp; Sync Visual Editor
                    </button>
                    <button
                      type="button"
                      className="cp-btn cp-btn-primary"
                      onClick={() => handleApplyRawJson(true)}
                      disabled={saving}
                    >
                      <Save size={14} />
                      <span>Save JSON to Disk</span>
                    </button>
                  </div>
                </div>

                {rawJsonError && (
                  <div className="cp-alert-error" role="alert">
                    <AlertCircle size={16} />
                    <span className="mono-text">{rawJsonError}</span>
                  </div>
                )}

                <textarea
                  className="json-editor-area"
                  value={rawJsonText}
                  onChange={(e) => {
                    setRawJsonText(e.target.value);
                    setRawJsonError(null);
                  }}
                  spellCheck={false}
                />
              </section>
            )}
          </>
        )}
      </main>

      {/* ================= SLIDE-OVER STATE EDITOR DRAWER ================= */}
      {editingState && (
        <>
          <div className="drawer-backdrop" onClick={() => setEditingState(null)} />
          <aside className="drawer-panel" role="dialog" aria-modal="true" aria-labelledby="state-drawer-title">
            <header className="drawer-header">
              <div>
                <span className="cp-label">{selectedPersona} · State Definition</span>
                <h2 id="state-drawer-title" className="drawer-title">
                  {editingState.originalName ? `Edit: ${editingState.originalName}` : "Create New State"}
                </h2>
              </div>
              <button
                type="button"
                className="cp-btn-icon"
                onClick={() => setEditingState(null)}
                aria-label="Close state editor"
              >
                <X size={18} />
              </button>
            </header>

            <div className="drawer-body">
              <label className="cp-field">
                <span className="cp-label">State Name</span>
                <input
                  type="text"
                  className="cp-input"
                  placeholder="e.g. Lab Test Inquiry"
                  value={editingState.name}
                  onChange={(e) => setEditingState({ ...editingState, name: e.target.value })}
                />
              </label>

              <label className="cp-field">
                <span className="cp-label">Description</span>
                <textarea
                  className="cp-textarea"
                  rows={2}
                  placeholder="When does this state trigger?"
                  value={editingState.data.description}
                  onChange={(e) =>
                    setEditingState({
                      ...editingState,
                      data: { ...editingState.data, description: e.target.value },
                    })
                  }
                />
              </label>

              <div className="form-grid-3">
                <label className="cp-field">
                  <span className="cp-label">Intent</span>
                  <select
                    className="cp-select"
                    value={editingState.data.intent}
                    onChange={(e) =>
                      setEditingState({
                        ...editingState,
                        data: { ...editingState.data, intent: e.target.value },
                      })
                    }
                  >
                    {INTENT_OPTIONS.map((opt) => (
                      <option key={opt} value={opt}>
                        {opt}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="cp-field">
                  <span className="cp-label">Decision Code</span>
                  <input
                    type="text"
                    className="cp-input mono-text"
                    value={editingState.data.decision}
                    onChange={(e) =>
                      setEditingState({
                        ...editingState,
                        data: { ...editingState.data, decision: e.target.value },
                      })
                    }
                  />
                </label>

                <label className="cp-field">
                  <span className="cp-label">Priority (1-100)</span>
                  <input
                    type="number"
                    className="cp-input mono-text"
                    value={editingState.data.priority}
                    onChange={(e) =>
                      setEditingState({
                        ...editingState,
                        data: { ...editingState.data, priority: Number(e.target.value) },
                      })
                    }
                  />
                </label>
              </div>

              <label className="cp-field">
                <span className="cp-label">Tool Name (optional — leave empty if none)</span>
                <input
                  type="text"
                  className="cp-input mono-text"
                  placeholder="e.g. book_appointment, check_appointment"
                  value={editingState.data.tool || ""}
                  onChange={(e) =>
                    setEditingState({
                      ...editingState,
                      data: { ...editingState.data, tool: e.target.value || null },
                    })
                  }
                />
              </label>

              <label className="cp-field">
                <span className="cp-label">LLM Context Instruction</span>
                <textarea
                  className="cp-textarea"
                  rows={3}
                  placeholder="Short focused instruction for the LLM when this state is active..."
                  value={editingState.data.llm_context}
                  onChange={(e) =>
                    setEditingState({
                      ...editingState,
                      data: { ...editingState.data, llm_context: e.target.value },
                    })
                  }
                />
              </label>

              {/* Response Templates List */}
              <div className="cp-field">
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                  <span className="cp-label">Spoken Tamil / Tanglish Templates ({editingState.data.templates.length})</span>
                  <button
                    type="button"
                    className="cp-btn cp-btn-subtle"
                    style={{ padding: "4px 10px", fontSize: 12 }}
                    onClick={() =>
                      setEditingState({
                        ...editingState,
                        data: { ...editingState.data, templates: [...editingState.data.templates, ""] },
                      })
                    }
                  >
                    <Plus size={13} />
                    <span>Add Template</span>
                  </button>
                </div>

                {editingState.data.templates.length === 0 ? (
                  <div style={{ fontSize: 12, color: "var(--on-surface-variant)" }}>
                    No fixed templates — assistant will use LLM context dynamically.
                  </div>
                ) : (
                  <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                    {editingState.data.templates.map((tmpl, idx) => (
                      <div key={idx} className="template-item-row">
                        <textarea
                          className="cp-textarea"
                          rows={2}
                          value={tmpl}
                          placeholder="Enter spoken Tamil / Tanglish response template..."
                          onChange={(e) => {
                            const next = [...editingState.data.templates];
                            next[idx] = e.target.value;
                            setEditingState({
                              ...editingState,
                              data: { ...editingState.data, templates: next },
                            });
                          }}
                        />
                        <button
                          type="button"
                          className="cp-btn-icon"
                          title="Remove template"
                          onClick={() =>
                            setEditingState({
                              ...editingState,
                              data: {
                                ...editingState.data,
                                templates: editingState.data.templates.filter((_, i) => i !== idx),
                              },
                            })
                          }
                        >
                          <Trash2 size={15} />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <ChipListEditor
                label="Match Keywords"
                placeholder="Type Tamil or English keyword and press Enter..."
                items={editingState.data.keywords}
                onChange={(keywords) =>
                  setEditingState({ ...editingState, data: { ...editingState.data, keywords } })
                }
              />

              <ChipListEditor
                label="Negative Keywords (veto)"
                placeholder="Words that block this state..."
                items={editingState.data.negative_keywords || []}
                onChange={(negative_keywords) =>
                  setEditingState({ ...editingState, data: { ...editingState.data, negative_keywords } })
                }
              />

              <ChipListEditor
                label="Regex Patterns"
                placeholder="Optional regex pattern..."
                items={editingState.data.patterns || []}
                onChange={(patterns) =>
                  setEditingState({ ...editingState, data: { ...editingState.data, patterns } })
                }
                mono
              />

              <ChipListEditor
                label="Next States"
                placeholder="Optional target state name..."
                items={editingState.data.next_states || []}
                onChange={(next_states) =>
                  setEditingState({ ...editingState, data: { ...editingState.data, next_states } })
                }
              />
            </div>

            <footer className="drawer-footer">
              <div>
                {editingState.originalName && (
                  <button
                    type="button"
                    className="cp-btn cp-btn-danger"
                    onClick={() => deleteState(editingState.originalName!)}
                  >
                    <Trash2 size={14} />
                    <span>Delete State</span>
                  </button>
                )}
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                <button type="button" className="cp-btn cp-btn-secondary" onClick={() => setEditingState(null)}>
                  Cancel
                </button>
                <button type="button" className="cp-btn cp-btn-primary" onClick={commitStateDrawer}>
                  <CheckCircle2 size={15} />
                  <span>Apply State</span>
                </button>
              </div>
            </footer>
          </aside>
        </>
      )}

      {/* ================= SLIDE-OVER DOCTOR EDITOR DRAWER ================= */}
      {editingDoctor && (
        <>
          <div className="drawer-backdrop" onClick={() => setEditingDoctor(null)} />
          <aside className="drawer-panel" role="dialog" aria-modal="true" aria-labelledby="doctor-drawer-title">
            <header className="drawer-header">
              <div>
                <span className="cp-label">{selectedPersona} · Specialist Doctor</span>
                <h2 id="doctor-drawer-title" className="drawer-title">
                  {editingDoctor.index !== null ? `Edit: ${editingDoctor.data.name}` : "Add Doctor to Roster"}
                </h2>
              </div>
              <button
                type="button"
                className="cp-btn-icon"
                onClick={() => setEditingDoctor(null)}
                aria-label="Close doctor editor"
              >
                <X size={18} />
              </button>
            </header>

            <div className="drawer-body">
              <label className="cp-field">
                <span className="cp-label">Doctor Name</span>
                <input
                  type="text"
                  className="cp-input"
                  placeholder="e.g. Dr. Bharath G"
                  value={editingDoctor.data.name}
                  onChange={(e) =>
                    setEditingDoctor({
                      ...editingDoctor,
                      data: { ...editingDoctor.data, name: e.target.value },
                    })
                  }
                />
              </label>

              <label className="cp-field">
                <span className="cp-label">Consulting Field / Department</span>
                <input
                  type="text"
                  className="cp-input"
                  placeholder="e.g. Cardiology"
                  value={editingDoctor.data.department}
                  onChange={(e) =>
                    setEditingDoctor({
                      ...editingDoctor,
                      data: { ...editingDoctor.data, department: e.target.value },
                    })
                  }
                />
              </label>

              {/* Doctor Availability Toggle */}
              <label className="toggle-row">
                <div>
                  <div style={{ fontSize: 13, fontWeight: 600 }}>Doctor Available</div>
                  <div style={{ fontSize: 12, color: "var(--on-surface-variant)" }}>
                    When unchecked, AI informs callers this doctor is unavailable and suggests alternatives
                  </div>
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                  <span
                    className={`cp-pill ${editingDoctor.data.available !== false ? "cp-pill-booked" : "cp-pill-cancelled"}`}
                  >
                    {editingDoctor.data.available !== false ? "Available" : "Unavailable"}
                  </span>
                  <input
                    type="checkbox"
                    checked={editingDoctor.data.available !== false}
                    onChange={(e) =>
                      setEditingDoctor({
                        ...editingDoctor,
                        data: { ...editingDoctor.data, available: e.target.checked },
                      })
                    }
                  />
                </div>
              </label>

              {/* Doctor Consultation Timing Picker + Custom Input */}
              <div className="cp-field">
                <span className="cp-label">Available Timing (quick start/end picker)</span>
                <div className="form-grid-2">
                  <select
                    className="cp-select mono-text"
                    value={parseSimpleTimingRange(editingDoctor.data.available_timing).from}
                    onChange={(e) => {
                      const curTo = parseSimpleTimingRange(editingDoctor.data.available_timing).to;
                      setEditingDoctor({
                        ...editingDoctor,
                        data: { ...editingDoctor.data, available_timing: `${e.target.value} - ${curTo}` },
                      });
                    }}
                    aria-label="Doctor available from time"
                  >
                    {TIME_SLOTS.map((t) => (
                      <option key={`from-${t}`} value={t}>
                        From: {t}
                      </option>
                    ))}
                  </select>
                  <select
                    className="cp-select mono-text"
                    value={parseSimpleTimingRange(editingDoctor.data.available_timing).to}
                    onChange={(e) => {
                      const curFrom = parseSimpleTimingRange(editingDoctor.data.available_timing).from;
                      setEditingDoctor({
                        ...editingDoctor,
                        data: { ...editingDoctor.data, available_timing: `${curFrom} - ${e.target.value}` },
                      });
                    }}
                    aria-label="Doctor available to time"
                  >
                    {TIME_SLOTS.map((t) => (
                      <option key={`to-${t}`} value={t}>
                        To: {t}
                      </option>
                    ))}
                  </select>
                </div>
                <input
                  type="text"
                  className="cp-input mono-text"
                  style={{ marginTop: 6 }}
                  placeholder="e.g. 9:00 AM - 5:00 PM or 10:00 AM - 1:00 PM, 5:00 PM - 8:00 PM"
                  value={editingDoctor.data.available_timing}
                  onChange={(e) =>
                    setEditingDoctor({
                      ...editingDoctor,
                      data: { ...editingDoctor.data, available_timing: e.target.value },
                    })
                  }
                />
              </div>

              <ChipListEditor
                label="Name Aliases (English & Tamil)"
                placeholder="e.g. dr bharath, பரத்"
                items={editingDoctor.data.aliases}
                onChange={(aliases) =>
                  setEditingDoctor({ ...editingDoctor, data: { ...editingDoctor.data, aliases } })
                }
              />

              <ChipListEditor
                label="Specialty & Symptom Keywords (for caller matching)"
                placeholder="e.g. cardiologist, heart, ஹார்ட்"
                items={editingDoctor.data.specialty_keywords}
                onChange={(specialty_keywords) =>
                  setEditingDoctor({ ...editingDoctor, data: { ...editingDoctor.data, specialty_keywords } })
                }
              />
            </div>

            <footer className="drawer-footer">
              <div>
                {editingDoctor.index !== null && (
                  <button
                    type="button"
                    className="cp-btn cp-btn-danger"
                    onClick={() => deleteDoctor(editingDoctor.index!, editingDoctor.data.name)}
                  >
                    <Trash2 size={14} />
                    <span>Remove Doctor</span>
                  </button>
                )}
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                <button type="button" className="cp-btn cp-btn-secondary" onClick={() => setEditingDoctor(null)}>
                  Cancel
                </button>
                <button type="button" className="cp-btn cp-btn-primary" onClick={commitDoctorDrawer}>
                  <CheckCircle2 size={15} />
                  <span>Apply Doctor</span>
                </button>
              </div>
            </footer>
          </aside>
        </>
      )}
    </div>
  );
};
