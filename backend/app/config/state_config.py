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


class PersonaStatesDefinition(BaseModel):
    """Pydantic schema for a persona's complete state configuration."""

    persona: str
    display_name: str = ""
    mode: str = "conversational_nlp"  # "state_machine" | "conversational_nlp"
    role_summary: str = ""
    use_llm_nlu_fallback: bool = False
    direct_tool_execution: bool = True
    states: Dict[str, StateDefinition] = Field(default_factory=dict)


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
                    "default_persona": "RECEPTIONIST",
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
        default_p = str(cfg.get("default_persona") or "RECEPTIONIST").strip().upper()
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

            defn = PersonaStatesDefinition(
                persona=active,
                display_name=str(pcfg.get("display_name") or active.replace("_", " ").title()),
                mode=str(pcfg.get("mode") or "conversational_nlp"),
                role_summary=str(pcfg.get("role_summary") or ""),
                use_llm_nlu_fallback=bool(pcfg.get("use_llm_nlu_fallback", False)),
                direct_tool_execution=bool(pcfg.get("direct_tool_execution", True)),
                states=states_out,
            )
            self._cached_personas[active] = defn
            return defn

    def get_state_templates(
        self,
        persona: Optional[str] = None,
        *,
        ai_title: Optional[str] = None,
    ) -> Dict[str, List[str]]:
        """Return `{state_name: [template_str, ...]}` for `persona`.

        When `ai_title` is provided, replaces `{ai_title}` placeholders; otherwise preserves
        `{ai_title}` so callers can interpolate their active session/settings title cleanly.
        """
        defn = self.get_persona_definition(persona)
        title = (ai_title or "").strip() if ai_title is not None else None

        out: Dict[str, List[str]] = {}
        for s_name, s_def in defn.states.items():
            if s_def.templates:
                if title is not None:
                    out[s_name] = [t.replace("{ai_title}", title or "Assistant") for t in s_def.templates]
                else:
                    out[s_name] = list(s_def.templates)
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

    def list_persona_states(self, persona: Optional[str] = None) -> Dict[str, Any]:
        defn = self.get_persona_definition(persona)
        return {
            "persona": defn.persona,
            "display_name": defn.display_name,
            "mode": defn.mode,
            "role_summary": defn.role_summary,
            "use_llm_nlu_fallback": defn.use_llm_nlu_fallback,
            "direct_tool_execution": defn.direct_tool_execution,
            "config_file": str(self.config_path),
            "state_count": len(defn.states),
            "states": {name: copy.deepcopy(s.model_dump()) for name, s in defn.states.items()},
        }

    def list_all_personas(self) -> List[str]:
        cfg = self._load_config()
        personas = cfg.get("personas") or {}
        return [str(k) for k in personas.keys()]


_states_registry_instance: Optional[PersonaStatesRegistry] = None


def get_persona_states_registry() -> PersonaStatesRegistry:
    global _states_registry_instance
    if _states_registry_instance is None:
        _states_registry_instance = PersonaStatesRegistry()
    return _states_registry_instance
