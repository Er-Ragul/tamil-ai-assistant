"""Hot-reloading persona-specific state definition registry (`states_config.json`).

Decouples multi-state conversation definitions, NLP keywords/patterns, templates, and
focused per-state LLM instructions from `prompts/system_prompt.txt` so:
  - each `PERSONA` can customize its own states cleanly in `states_config.json`,
  - the local NLP State Processor identifies the active state in <2 ms between STT and LLM,
  - only the focused active-state context is sent to the LLM (eliminating prompt bloat).
"""

from __future__ import annotations

import copy
import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.config.persona_tools import DEFAULT_PERSONA_ALIASES, get_persona_tools_registry
from app.config.settings import Settings, get_settings, reload_env_settings

logger = logging.getLogger(__name__)


class StateDefinition(BaseModel):
    """Pydantic schema for one customizable conversation state in `states_config.json`."""

    name: str
    description: str = ""
    intent: str = "keep"
    decision: str = "keep"
    priority: int = 30
    keywords: List[str] = Field(default_factory=list)
    negative_keywords: List[str] = Field(default_factory=list)
    patterns: List[str] = Field(default_factory=list)
    llm_context: str = ""
    templates: List[str] = Field(default_factory=list)
    tool: Optional[str] = None
    next_states: List[str] = Field(default_factory=list)


class DoctorDefinition(BaseModel):
    """Pydantic schema for one hospital doctor entry in `states_config.json`."""

    name: str
    department: str = "General Consultation"
    available: bool = True
    available_timing: str = "9:00 AM - 5:00 PM"
    aliases: List[str] = Field(default_factory=list)
    specialty_keywords: List[str] = Field(default_factory=list)


class PersonaStatesDefinition(BaseModel):
    """Pydantic schema for a persona's complete state configuration."""

    persona: str
    display_name: str = ""
    mode: str = "conversational_nlp"  # "state_machine" | "conversational_nlp"
    role_summary: str = ""
    hospital_timing: str = "8:00 AM - 9:00 PM"
    use_llm_nlu_fallback: bool = False
    direct_tool_execution: bool = True
    doctors: List[DoctorDefinition] = Field(default_factory=list)
    states: Dict[str, StateDefinition] = Field(default_factory=dict)


def format_timing_for_speech(timing: Optional[str]) -> str:
    """Convert a clock timing window like '9:00 AM - 5:00 PM' into natural spoken Tanglish.

    Examples:
      - '8:00 AM - 9:00 PM' -> '8 AM-ல இருந்து 9 PM'
      - '9:30 AM - 1:30 PM' -> '9:30 AM-ல இருந்து 1:30 PM'
      - '10:00 AM - 1:00 PM, 5:00 PM - 8:00 PM' -> '10 AM-ல இருந்து 1 PM, மற்றும் 5 PM-ல இருந்து 8 PM'
    """
    import re as _re

    raw = (timing or "").strip()
    if not raw:
        return "8 AM-ல இருந்து 9 PM"

    def _clean_clock(tok: str) -> str:
        t = _re.sub(r":00(?=\s*(?:AM|PM)\b)", "", tok.strip(), flags=_re.IGNORECASE)
        return _re.sub(r"\s+", " ", t).strip()

    segments = [seg.strip() for seg in raw.split(",") if seg.strip()]
    spoken_parts: List[str] = []
    for seg in segments:
        m = _re.match(r"^(.+?)\s*(?:-|–|—|\bto\b)\s*(.+)$", seg, flags=_re.IGNORECASE)
        if m:
            start_s = _clean_clock(m.group(1))
            end_s = _clean_clock(m.group(2))
            spoken_parts.append(f"{start_s}-ல இருந்து {end_s}")
        else:
            spoken_parts.append(_clean_clock(seg))
    if len(spoken_parts) == 1:
        return spoken_parts[0]
    return ", ".join(spoken_parts[:-1]) + f", மற்றும் {spoken_parts[-1]}"


class PersonaStatesRegistry:
    """Hot-reloading registry mapping each persona to its customizable state definitions."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        config_path: Optional[Path] = None,
    ) -> None:
        self._explicit_settings = settings is not None
        self.settings = settings or get_settings()
        self._explicit_path = config_path
        self._lock = threading.RLock()
        self._cached_mtime: float = -1.0
        self._cached_config: Dict[str, Any] = {}
        self._cached_personas: Dict[str, PersonaStatesDefinition] = {}

    @property
    def config_path(self) -> Path:
        if self._explicit_path is not None:
            return self._explicit_path
        return self.settings.resolved_states_config_file

    @property
    def last_loaded_mtime(self) -> float:
        self._load_config()
        return self._cached_mtime

    def _load_config(self) -> Dict[str, Any]:
        with self._lock:
            path = self.config_path
            try:
                mtime = path.stat().st_mtime if path.is_file() else -1.0
            except OSError:
                mtime = -1.0
            if self._cached_config and mtime == self._cached_mtime:
                return self._cached_config

            if path.is_file():
                try:
                    parsed = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(parsed, dict):
                        self._cached_config = parsed
                        self._cached_mtime = mtime
                        self._cached_personas = {}
                        logger.info("Loaded persona states config from %s", path)
                        return self._cached_config
                except Exception as exc:
                    logger.warning("Failed parsing states config %s: %s", path, exc)

            if not self._cached_config:
                self._cached_config = {
                    "version": "1.0",
                    "default_persona": "GENERAL_ASSISTANT",
                    "persona_aliases": dict(DEFAULT_PERSONA_ALIASES),
                    "personas": {},
                }
                self._cached_mtime = mtime
                self._cached_personas = {}
            return self._cached_config

    def normalize_persona_name(self, raw_persona: Optional[str]) -> str:
        cfg = self._load_config()
        aliases = {**DEFAULT_PERSONA_ALIASES}
        cfg_aliases = cfg.get("persona_aliases")
        if isinstance(cfg_aliases, dict):
            for k, v in cfg_aliases.items():
                if isinstance(k, str) and isinstance(v, str):
                    aliases[k.strip().upper()] = v.strip().upper()
        default_p = str(cfg.get("default_persona") or "GENERAL_ASSISTANT").strip().upper()
        cleaned = (raw_persona or "").strip().upper()
        if not cleaned:
            cleaned = default_p
        return aliases.get(cleaned, cleaned)

    def get_active_persona(self, persona_override: Optional[str] = None) -> str:
        if persona_override is not None and persona_override.strip():
            return self.normalize_persona_name(persona_override)
        if self._explicit_settings and "persona" in self.settings.model_fields_set:
            return self.normalize_persona_name(self.settings.persona)
        try:
            return self.normalize_persona_name(reload_env_settings().persona)
        except Exception:
            return get_persona_tools_registry().get_active_persona()

    def get_persona_definition(self, persona: Optional[str] = None) -> PersonaStatesDefinition:
        with self._lock:
            cfg = self._load_config()
            active = self.get_active_persona(persona)
            if active in self._cached_personas:
                return self._cached_personas[active]

            raw_personas = cfg.get("personas") or {}
            pcfg = raw_personas.get(active)
            if not isinstance(pcfg, dict):
                defn = PersonaStatesDefinition(
                    persona=active,
                    display_name=active.replace("_", " ").title(),
                    mode="conversational_nlp",
                    role_summary="",
                    states={},
                )
                self._cached_personas[active] = defn
                return defn

            states_out: Dict[str, StateDefinition] = {}
            raw_states = pcfg.get("states") or {}
            if isinstance(raw_states, dict):
                for s_name, s_val in raw_states.items():
                    if not isinstance(s_name, str) or not isinstance(s_val, dict):
                        continue
                    states_out[s_name] = StateDefinition(
                        name=s_name,
                        description=str(s_val.get("description") or ""),
                        intent=str(s_val.get("intent") or "keep"),
                        decision=str(s_val.get("decision") or "keep"),
                        priority=int(s_val.get("priority", 30)),
                        keywords=[str(x) for x in (s_val.get("keywords") or []) if str(x).strip()],
                        negative_keywords=[
                            str(x) for x in (s_val.get("negative_keywords") or []) if str(x).strip()
                        ],
                        patterns=[str(x) for x in (s_val.get("patterns") or []) if str(x).strip()],
                        llm_context=str(s_val.get("llm_context") or ""),
                        templates=[str(x) for x in (s_val.get("templates") or []) if str(x).strip()],
                        tool=str(s_val["tool"]).strip() if s_val.get("tool") else None,
                        next_states=[str(x) for x in (s_val.get("next_states") or []) if str(x).strip()],
                    )

            doctors_out: List[DoctorDefinition] = []
            raw_doctors = pcfg.get("doctors") or []
            if isinstance(raw_doctors, list):
                for d_val in raw_doctors:
                    if not isinstance(d_val, dict) or not str(d_val.get("name") or "").strip():
                        continue
                    doctors_out.append(
                        DoctorDefinition(
                            name=str(d_val["name"]).strip(),
                            department=str(d_val.get("department") or "General Consultation").strip(),
                            available=bool(d_val.get("available", True)),
                            available_timing=str(d_val.get("available_timing") or "9:00 AM - 5:00 PM").strip(),
                            aliases=[str(x).strip() for x in (d_val.get("aliases") or []) if str(x).strip()],
                            specialty_keywords=[
                                str(x).strip() for x in (d_val.get("specialty_keywords") or []) if str(x).strip()
                            ],
                        )
                    )

            defn = PersonaStatesDefinition(
                persona=active,
                display_name=str(pcfg.get("display_name") or active.replace("_", " ").title()),
                mode=str(pcfg.get("mode") or "conversational_nlp"),
                role_summary=str(pcfg.get("role_summary") or ""),
                hospital_timing=str(pcfg.get("hospital_timing") or "8:00 AM - 9:00 PM").strip(),
                use_llm_nlu_fallback=bool(pcfg.get("use_llm_nlu_fallback", False)),
                direct_tool_execution=bool(pcfg.get("direct_tool_execution", True)),
                doctors=doctors_out,
                states=states_out,
            )
            self._cached_personas[active] = defn
            return defn

    def get_state_templates(
        self,
        persona: Optional[str] = None,
        *,
        ai_title: Optional[str] = None,
        ai_name: Optional[str] = None,
    ) -> Dict[str, List[str]]:
        """Return `{state_name: [template_str, ...]}` for `persona`.

        When `ai_title` or `ai_name` is provided, replaces `{ai_title}` / `{ai_name}` placeholders;
        otherwise preserves them so callers can interpolate their active session/settings values cleanly.
        """
        defn = self.get_persona_definition(persona)
        title = (ai_title or "").strip() if ai_title is not None else None
        name = (ai_name or "").strip() if ai_name is not None else None
        if title is not None and name is None:
            try:
                name = (reload_env_settings().ai_name or "").strip() or title or "Assistant"
            except Exception:
                name = title or "Assistant"
        spoken_hospital_timing = format_timing_for_speech(defn.hospital_timing)

        out: Dict[str, List[str]] = {}
        for s_name, s_def in defn.states.items():
            if s_def.templates:
                rendered = [t.replace("{hospital_timing}", spoken_hospital_timing) for t in s_def.templates]
                if title is not None or name is not None:
                    out[s_name] = [
                        t.replace("{ai_title}", (title or name or "Assistant"))
                        .replace("{ai_name}", (name or title or "Assistant"))
                        for t in rendered
                    ]
                else:
                    out[s_name] = rendered
        return out

    def get_state_definition(
        self,
        state_name: str,
        persona: Optional[str] = None,
    ) -> Optional[StateDefinition]:
        defn = self.get_persona_definition(persona)
        if state_name in defn.states:
            return defn.states[state_name]
        low = state_name.strip().lower()
        for k, v in defn.states.items():
            if k.lower() == low:
                return v
        return None

    def get_doctors(self, persona: Optional[str] = None) -> List[DoctorDefinition]:
        """Return configured doctors for `persona` (hot-reloaded from `states_config.json`)."""
        return list(self.get_persona_definition(persona).doctors)

    def get_available_alternatives(
        self,
        department: str,
        *,
        exclude_names: Optional[set[str]] = None,
        persona: Optional[str] = None,
    ) -> List[DoctorDefinition]:
        """Return available doctors in the same department/specialty family, excluding `exclude_names`."""
        excl = {n.strip().lower() for n in (exclude_names or set())}
        target_dl = (department or "").strip().lower()

        def _family(d: str) -> str:
            dl = d.strip().lower()
            if "cardio" in dl or "heart" in dl:
                return "cardio"
            if "neuro" in dl or "spine" in dl:
                return "neuro"
            return dl

        target_fam = _family(target_dl)
        out: List[DoctorDefinition] = []
        for doc in self.get_doctors(persona):
            if not doc.available:
                continue
            if doc.name.strip().lower() in excl:
                continue
            if _family(doc.department) == target_fam:
                out.append(doc)
        return out

    def match_doctors(
        self,
        text: str,
        persona: Optional[str] = None,
    ) -> tuple[List[DoctorDefinition], List[str], bool]:
        """Match doctors by explicit name/alias OR specialty keyword from `states_config.json`.

        Returns `(matched_doctors, matched_departments, matched_by_explicit_name)`.
        """
        import re as _re

        txt = (text or "").strip().lower()
        if not txt:
            return [], [], False

        doctors = self.get_doctors(persona)
        if not doctors:
            return [], [], False

        def _hit(term: str) -> bool:
            t = term.strip().lower()
            if not t:
                return False
            if t.isascii():
                return bool(_re.search(rf"(?<![a-z0-9]){_re.escape(t)}(?![a-z0-9])", txt))
            return t in txt

        # 1. Explicit doctor name / alias match first (highest precision)
        by_name: List[DoctorDefinition] = []
        seen_names: set[str] = set()
        for doc in doctors:
            candidates = [doc.name, *doc.aliases]
            if any(_hit(c) for c in candidates):
                if doc.name not in seen_names:
                    by_name.append(doc)
                    seen_names.add(doc.name)

        # 2. Specialty / consulting field keyword match (handles multi-specialty requests!)
        by_spec: List[DoctorDefinition] = []
        matched_depts: List[str] = []
        seen_depts: set[str] = set()
        for doc in doctors:
            dept_terms = [doc.department, *doc.specialty_keywords]
            if any(_hit(t) for t in dept_terms):
                if doc.name not in seen_names:
                    by_spec.append(doc)
                    seen_names.add(doc.name)
                if doc.department not in seen_depts:
                    matched_depts.append(doc.department)
                    seen_depts.add(doc.department)

        # Include departments of explicitly named doctors too
        for doc in by_name:
            if doc.department not in seen_depts:
                matched_depts.insert(0, doc.department)
                seen_depts.add(doc.department)

        combined = by_name + by_spec
        return combined, matched_depts, bool(by_name)

    def list_persona_states(self, persona: Optional[str] = None) -> Dict[str, Any]:
        defn = self.get_persona_definition(persona)
        return {
            "persona": defn.persona,
            "display_name": defn.display_name,
            "mode": defn.mode,
            "role_summary": defn.role_summary,
            "hospital_timing": defn.hospital_timing,
            "use_llm_nlu_fallback": defn.use_llm_nlu_fallback,
            "direct_tool_execution": defn.direct_tool_execution,
            "config_file": str(self.config_path),
            "doctor_count": len(defn.doctors),
            "doctors": [d.model_dump() for d in defn.doctors],
            "state_count": len(defn.states),
            "states": {name: copy.deepcopy(s.model_dump()) for name, s in defn.states.items()},
        }

    def list_all_personas(self) -> List[str]:
        cfg = self._load_config()
        personas = cfg.get("personas") or {}
        return [str(k) for k in personas.keys()]

    def get_raw_config(self) -> Dict[str, Any]:
        """Return a deep copy of the full `states_config.json` document (hot-reloaded)."""
        with self._lock:
            return copy.deepcopy(self._load_config())

    def save_raw_config(self, config_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate, atomically persist `states_config.json` to disk, and hot-reload in memory."""
        import os as _os

        if not isinstance(config_data, dict):
            raise ValueError("Configuration root must be a JSON object.")

        personas_raw = config_data.get("personas")
        if not isinstance(personas_raw, dict) or not personas_raw:
            raise ValueError("`personas` must be a non-empty JSON object.")

        version = str(config_data.get("version") or "1.0").strip() or "1.0"
        default_persona = str(config_data.get("default_persona") or next(iter(personas_raw.keys()))).strip().upper()

        aliases_raw = config_data.get("persona_aliases") or {}
        if not isinstance(aliases_raw, dict):
            raise ValueError("`persona_aliases` must be an object mapping alias -> persona.")
        clean_aliases: Dict[str, str] = {}
        for ak, av in aliases_raw.items():
            k = str(ak).strip().upper()
            v = str(av).strip().upper()
            if k and v:
                clean_aliases[k] = v

        clean_personas: Dict[str, Any] = {}
        for raw_pname, pval in personas_raw.items():
            pname = str(raw_pname).strip().upper()
            if not pname or not isinstance(pval, dict):
                raise ValueError(f"Invalid persona entry '{raw_pname}'.")

            mode = str(pval.get("mode") or "conversational_nlp").strip()
            if mode not in ("state_machine", "conversational_nlp"):
                raise ValueError(f"Persona '{pname}' mode must be 'state_machine' or 'conversational_nlp'.")

            raw_states = pval.get("states")
            if raw_states is None:
                raw_states = {}
            if not isinstance(raw_states, dict):
                raise ValueError(f"Persona '{pname}' states must be a JSON object.")

            clean_states: Dict[str, Any] = {}
            for sname, sval in raw_states.items():
                sk = str(sname).strip()
                if not sk or not isinstance(sval, dict):
                    raise ValueError(f"Invalid state '{sname}' in persona '{pname}'.")
                # Validate through StateDefinition Pydantic model
                validated_state = StateDefinition(
                    name=sk,
                    description=str(sval.get("description") or ""),
                    intent=str(sval.get("intent") or "keep"),
                    decision=str(sval.get("decision") or "keep"),
                    priority=int(sval.get("priority", 30)),
                    keywords=[str(x).strip() for x in (sval.get("keywords") or []) if str(x).strip()],
                    negative_keywords=[
                        str(x).strip() for x in (sval.get("negative_keywords") or []) if str(x).strip()
                    ],
                    patterns=[str(x).strip() for x in (sval.get("patterns") or []) if str(x).strip()],
                    llm_context=str(sval.get("llm_context") or ""),
                    templates=[str(x).strip() for x in (sval.get("templates") or []) if str(x).strip()],
                    tool=str(sval["tool"]).strip() if sval.get("tool") else None,
                    next_states=[str(x).strip() for x in (sval.get("next_states") or []) if str(x).strip()],
                )
                state_entry: Dict[str, Any] = {
                    "description": validated_state.description,
                    "intent": validated_state.intent,
                    "decision": validated_state.decision,
                    "priority": validated_state.priority,
                    "keywords": validated_state.keywords,
                }
                if validated_state.negative_keywords:
                    state_entry["negative_keywords"] = validated_state.negative_keywords
                if validated_state.patterns:
                    state_entry["patterns"] = validated_state.patterns
                if validated_state.tool:
                    state_entry["tool"] = validated_state.tool
                if validated_state.next_states:
                    state_entry["next_states"] = validated_state.next_states
                state_entry["llm_context"] = validated_state.llm_context
                state_entry["templates"] = validated_state.templates
                clean_states[sk] = state_entry

            clean_doctors: List[Dict[str, Any]] = []
            raw_doctors = pval.get("doctors")
            if raw_doctors is not None:
                if not isinstance(raw_doctors, list):
                    raise ValueError(f"Persona '{pname}' doctors must be a list.")
                for dval in raw_doctors:
                    if not isinstance(dval, dict) or not str(dval.get("name") or "").strip():
                        raise ValueError(f"Each doctor in persona '{pname}' requires a non-empty name.")
                    vd = DoctorDefinition(
                        name=str(dval["name"]).strip(),
                        department=str(dval.get("department") or "General Consultation").strip(),
                        available=bool(dval.get("available", True)),
                        available_timing=str(dval.get("available_timing") or "9:00 AM - 5:00 PM").strip(),
                        aliases=[str(x).strip() for x in (dval.get("aliases") or []) if str(x).strip()],
                        specialty_keywords=[
                            str(x).strip() for x in (dval.get("specialty_keywords") or []) if str(x).strip()
                        ],
                    )
                    clean_doctors.append(vd.model_dump())

            persona_obj: Dict[str, Any] = {
                "display_name": str(pval.get("display_name") or pname.replace("_", " ").title()).strip(),
                "mode": mode,
                "role_summary": str(pval.get("role_summary") or "").strip(),
                "use_llm_nlu_fallback": bool(pval.get("use_llm_nlu_fallback", False)),
                "direct_tool_execution": bool(pval.get("direct_tool_execution", True)),
                "states": clean_states,
            }
            if pval.get("hospital_timing") is not None or pname == "RECEPTIONIST":
                persona_obj["hospital_timing"] = str(pval.get("hospital_timing") or "8:00 AM - 9:00 PM").strip()
            if clean_doctors or "doctors" in pval:
                persona_obj["doctors"] = clean_doctors
            clean_personas[pname] = persona_obj

        if default_persona not in clean_personas:
            default_persona = next(iter(clean_personas.keys()))

        normalized_doc: Dict[str, Any] = {
            "version": version,
            "default_persona": default_persona,
            "persona_aliases": clean_aliases,
            "personas": clean_personas,
        }

        with self._lock:
            target = self.config_path
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = target.with_suffix(target.suffix + ".tmp")
            tmp_path.write_text(
                json.dumps(normalized_doc, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            _os.replace(tmp_path, target)
            # Invalidate in-memory cache so next read picks up updated mtime & parsed definitions immediately
            self._cached_mtime = -1.0
            self._cached_raw = {}
            self._cached_personas.clear()
            self._load_config()
            return copy.deepcopy(normalized_doc)


_states_registry_instance: Optional[PersonaStatesRegistry] = None


def get_persona_states_registry() -> PersonaStatesRegistry:
    global _states_registry_instance
    if _states_registry_instance is None:
        _states_registry_instance = PersonaStatesRegistry()
    return _states_registry_instance
