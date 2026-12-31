"""Dynamic persona-specific tool configuration loader & authorization registry.

Reads `tools_config.json` (hot-reloaded automatically via mtime caching) and maps
the active `PERSONA` from `.env` to ONLY its permitted OpenAI/Gemma tool schemas
and n8n webhook endpoints.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import dotenv_values

from app.config.settings import PROJECT_ENV_FILE, Settings, get_settings, reload_env_settings

logger = logging.getLogger(__name__)

DEFAULT_PERSONA_ALIASES: Dict[str, str] = {
    "REPTIONIST": "RECEPTIONIST",
    "HOSPITAL_RECEPTIONIST": "RECEPTIONIST",
    "ASSISTANT": "GENERAL_ASSISTANT",
    "DEFAULT_ASSISTANT": "GENERAL_ASSISTANT",
    "TUTOR": "TAMIL_TUTOR",
}


class PersonaToolsRegistry:
    """Hot-reloading registry mapping each persona to its permitted tools & n8n endpoints."""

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

    @property
    def config_path(self) -> Path:
        if self._explicit_path is not None:
            return self._explicit_path
        return self.settings.resolved_tools_config_file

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
                        logger.info("Loaded persona tools config from %s", path)
                        return self._cached_config
                except Exception as exc:
                    logger.warning("Failed parsing tools config %s: %s", path, exc)

            # Safe minimal fallback if tools_config.json is absent or unreadable
            if not self._cached_config:
                self._cached_config = {
                    "version": "1.0",
                    "default_persona": "RECEPTIONIST",
                    "persona_aliases": dict(DEFAULT_PERSONA_ALIASES),
                    "personas": {},
                }
                self._cached_mtime = mtime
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
        """Resolve the active persona (explicit override > explicit Settings > live `.env` > default)."""
        if persona_override is not None and persona_override.strip():
            return self.normalize_persona_name(persona_override)
        if self._explicit_settings and "persona" in self.settings.model_fields_set:
            return self.normalize_persona_name(self.settings.persona)
        try:
            live = reload_env_settings()
            raw = live.persona
        except Exception:
            raw = self.settings.persona
        return self.normalize_persona_name(raw)

    def list_personas(self) -> List[Dict[str, Any]]:
        cfg = self._load_config()
        personas = cfg.get("personas") or {}
        out: List[Dict[str, Any]] = []
        for pid, pcfg in personas.items():
            if not isinstance(pcfg, dict):
                continue
            enabled = list(pcfg.get("enabled_tools") or [])
            out.append(
                {
                    "id": pid,
                    "display_name": str(pcfg.get("display_name") or pid.replace("_", " ").title()),
                    "description": str(pcfg.get("description") or ""),
                    "hospital_booking_mode": bool(pcfg.get("hospital_booking_mode", False)),
                    "enabled_tools": enabled,
                }
            )
        return out

    def get_persona_config(self, persona: Optional[str] = None) -> Dict[str, Any]:
        cfg = self._load_config()
        active = self.get_active_persona(persona)
        personas = cfg.get("personas") or {}
        pcfg = personas.get(active)
        if isinstance(pcfg, dict):
            return pcfg
        return {
            "display_name": active.replace("_", " ").title(),
            "description": "",
            "hospital_booking_mode": False,
            "enabled_tools": [],
            "tools": {},
        }

    def is_hospital_booking_persona(self, persona: Optional[str] = None) -> bool:
        pcfg = self.get_persona_config(persona)
        return bool(pcfg.get("hospital_booking_mode", False))

    def get_permitted_tool_names(self, persona: Optional[str] = None) -> List[str]:
        pcfg = self.get_persona_config(persona)
        tools_map = pcfg.get("tools") or {}
        enabled = pcfg.get("enabled_tools") or []
        return [
            str(name)
            for name in enabled
            if isinstance(name, str) and name in tools_map and isinstance(tools_map[name], dict)
        ]

    def is_tool_permitted(self, tool_name: str, persona: Optional[str] = None) -> bool:
        return tool_name in self.get_permitted_tool_names(persona)

    def get_tool_entry(self, tool_name: str, persona: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Return the full config entry (endpoint_env, endpoint_url, schema, action) ONLY if permitted."""
        if not self.is_tool_permitted(tool_name, persona):
            return None
        pcfg = self.get_persona_config(persona)
        entry = (pcfg.get("tools") or {}).get(tool_name)
        return copy.deepcopy(entry) if isinstance(entry, dict) else None

    def get_tool_spec(self, tool_name: str, persona: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Return the OpenAI/Gemma tool schema ONLY if `tool_name` is permitted for `persona`."""
        entry = self.get_tool_entry(tool_name, persona)
        if not entry:
            return None
        schema = entry.get("schema")
        return copy.deepcopy(schema) if isinstance(schema, dict) else None

    def get_permitted_tools(self, persona: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return all OpenAI/Gemma tool schemas permitted for the active persona."""
        specs: List[Dict[str, Any]] = []
        for name in self.get_permitted_tool_names(persona):
            spec = self.get_tool_spec(name, persona)
            if spec:
                specs.append(spec)
        return specs

    def resolve_tool_endpoint(
        self,
        tool_name: str,
        *,
        persona: Optional[str] = None,
        settings: Optional[Settings] = None,
    ) -> str:
        """Resolve a permitted tool's n8n webhook URL from `tools_config.json` or live `.env`."""
        entry = self.get_tool_entry(tool_name, persona)
        if not entry:
            return ""

        direct_url = str(entry.get("endpoint_url") or "").strip()
        if direct_url:
            return direct_url

        env_key = str(entry.get("endpoint_env") or "").strip()
        if not env_key:
            return ""

        attr_name = env_key.lower()
        # 1. Explicit Settings instance passed by caller/tests takes precedence if non-empty
        if settings is not None and hasattr(settings, attr_name):
            explicit_val = str(getattr(settings, attr_name) or "").strip()
            if explicit_val:
                return explicit_val

        # 2. Live hot-reloaded `.env` (supports both Settings fields & arbitrary custom *_API_URL vars!)
        try:
            live = reload_env_settings()
            if hasattr(live, attr_name):
                live_val = str(getattr(live, attr_name) or "").strip()
                if live_val:
                    return live_val
        except Exception:
            pass

        if PROJECT_ENV_FILE.is_file():
            env_vals = dotenv_values(PROJECT_ENV_FILE)
            raw_env = env_vals.get(env_key)
            if raw_env and str(raw_env).strip():
                return str(raw_env).strip()

        return str(os.getenv(env_key) or "").strip()


_registry_instance: Optional[PersonaToolsRegistry] = None


def get_persona_tools_registry() -> PersonaToolsRegistry:
    global _registry_instance
    if _registry_instance is None:
        _registry_instance = PersonaToolsRegistry()
    return _registry_instance
