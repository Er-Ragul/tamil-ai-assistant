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
                    "default_persona": "GENERAL_ASSISTANT",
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
        default_p = str(cfg.get("default_persona") or "GENERAL_ASSISTANT").strip().upper()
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

    def get_tool_execution_mode(self, tool_name: str, persona: Optional[str] = None) -> str:
        """Return a permitted tool's configured execution_mode (e.g. autonomous_read_only, human_in_the_loop)."""
        entry = self.get_tool_entry(tool_name, persona)
        if not entry:
            return ""
        return str(entry.get("execution_mode") or "").strip().lower()

    def get_tool_capability_metadata(self, tool_name: str, persona: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Return full JSON Schema capability descriptor (handler, schemas, state_keys, execution_mode)."""
        entry = self.get_tool_entry(tool_name, persona)
        if not entry:
            return None
        schema = entry.get("schema") if isinstance(entry.get("schema"), dict) else {}
        fn_def = schema.get("function") if isinstance(schema.get("function"), dict) else {}
        params_schema = fn_def.get("parameters") if isinstance(fn_def.get("parameters"), dict) else {"type": "object", "properties": {}}
        output_schema = entry.get("output_schema") if isinstance(entry.get("output_schema"), dict) else {"type": "object", "properties": {}}
        state_keys = entry.get("state_keys") if isinstance(entry.get("state_keys"), dict) else {"reads": [], "writes": []}
        intents = [str(i).strip().lower() for i in (entry.get("intents") or []) if str(i).strip()]
        if not intents:
            # Auto-derive default intent binding for user-created n8n webhooks (e.g. tool_name)
            intents = [tool_name.strip().lower()]
        return {
            "name": tool_name,
            "handler": str(entry.get("handler") or "").strip().lower(),
            "action": str(entry.get("action") or "").strip().lower(),
            "channel": str(entry.get("channel") or "").strip().lower(),
            "intents": intents,
            "execution_mode": str(entry.get("execution_mode") or "autonomous_read_only").strip().lower(),
            "requires_approval": bool(entry.get("requires_approval", False)),
            "description": str(fn_def.get("description") or entry.get("description") or ""),
            "parameters_schema": copy.deepcopy(params_schema),
            "output_schema": copy.deepcopy(output_schema),
            "state_keys": copy.deepcopy(state_keys),
            "entry": entry,
        }

    def list_tool_capabilities(self, persona: Optional[str] = None) -> List[Dict[str, Any]]:
        """List JSON Schema capability descriptors for all permitted tools in `persona`."""
        caps: List[Dict[str, Any]] = []
        for name in self.get_permitted_tool_names(persona):
            cap = self.get_tool_capability_metadata(name, persona=persona)
            if cap is not None:
                caps.append(cap)
        return caps

    def resolve_tool_by_intent(self, intent: str, persona: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Map an NLP intent name to its matching permitted JSON Schema capability."""
        target = (intent or "").strip().lower()
        if not target:
            return None
        for cap in self.list_tool_capabilities(persona=persona):
            if target in (cap.get("intents") or []):
                return cap
        return None

    def has_remote_webhook_tools(self, persona: Optional[str] = None) -> bool:
        """Return True if the persona has legacy non-standard external HTTP webhook tools."""
        for name in self.get_permitted_tool_names(persona):
            entry = self.get_tool_entry(name, persona)
            if not entry:
                continue
            handler = str(entry.get("handler") or "").strip().lower()
            if handler.startswith("local_") or handler == "n8n_webhook":
                continue
            if entry.get("endpoint_url") or entry.get("endpoint_env"):
                return True
        return False

    def list_n8n_webhooks(self, persona: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return all configured `handler == 'n8n_webhook'` entries for `persona` (including disabled)."""
        pcfg = self.get_persona_config(persona)
        tools_map = pcfg.get("tools") or {}
        enabled_set = set(str(x) for x in (pcfg.get("enabled_tools") or []))
        out: List[Dict[str, Any]] = []
        for tname, entry in tools_map.items():
            if not isinstance(entry, dict):
                continue
            if str(entry.get("handler") or "").strip().lower() != "n8n_webhook":
                continue
            fn_desc = ""
            schema = entry.get("schema")
            if isinstance(schema, dict):
                fn = schema.get("function")
                if isinstance(fn, dict):
                    fn_desc = str(fn.get("description") or "")
            out.append(
                {
                    "tool_name": str(tname),
                    "display_name": str(entry.get("display_name") or str(tname).replace("_", " ").title()),
                    "channel": str(entry.get("channel") or "automation").strip().lower(),
                    "action": str(entry.get("action") or "execute").strip().lower(),
                    "description": str(entry.get("description") or fn_desc),
                    "endpoint_url": str(entry.get("endpoint_url") or "").strip(),
                    "http_method": str(entry.get("http_method") or "POST").strip().upper(),
                    "execution_mode": str(entry.get("execution_mode") or "autonomous_read_only").strip().lower(),
                    "requires_approval": str(entry.get("execution_mode") or "").strip().lower() == "human_in_the_loop",
                    "enabled": bool(entry.get("enabled", tname in enabled_set)) and (tname in enabled_set),
                    "auth_header": str(entry.get("auth_header") or "Authorization").strip() or "Authorization",
                    "auth_token": str(entry.get("auth_token") or ""),
                    "timeout_seconds": float(entry.get("timeout_seconds") or 15.0),
                    "trigger_keywords": [str(k).strip() for k in (entry.get("trigger_keywords") or []) if str(k).strip()],
                    "default_params": copy.deepcopy(entry.get("default_params"))
                    if isinstance(entry.get("default_params"), dict)
                    else {},
                    "schema": copy.deepcopy(schema) if isinstance(schema, dict) else None,
                }
            )
        return out

    def get_n8n_webhook(self, tool_name: str, persona: Optional[str] = None) -> Optional[Dict[str, Any]]:
        target = (tool_name or "").strip()
        if not target:
            return None
        for wh in self.list_n8n_webhooks(persona):
            if wh["tool_name"] == target:
                return wh
        return None

    def _save_config_atomic(self, cfg: Dict[str, Any]) -> None:
        path = self.config_path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
        self._cached_config = copy.deepcopy(cfg)
        try:
            self._cached_mtime = path.stat().st_mtime
        except OSError:
            self._cached_mtime = -1.0

    def upsert_n8n_webhook(
        self,
        webhook_data: Dict[str, Any],
        *,
        persona: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validate and atomically add or update an n8n webhook tool in `tools_config.json`."""
        import re as _re

        raw_name = str(webhook_data.get("tool_name") or "").strip().lower()
        tool_name = _re.sub(r"[^a-z0-9_]+", "_", raw_name).strip("_")
        if not tool_name:
            raise ValueError("`tool_name` must contain letters, digits, or underscores (e.g. 'check_email').")
        if tool_name in ("get_system_metrics", "request_command_execution", "draft_email", "recall_email_draft"):
            raise ValueError(f"Tool name '{tool_name}' is reserved for built-in local capabilities.")

        endpoint_url = str(webhook_data.get("endpoint_url") or "").strip()
        if not endpoint_url or not endpoint_url.startswith(("http://", "https://")):
            raise ValueError("`endpoint_url` must be a valid http:// or https:// n8n webhook URL.")

        http_method = str(webhook_data.get("http_method") or "POST").strip().upper()
        if http_method not in ("POST", "GET", "PUT", "PATCH"):
            raise ValueError("`http_method` must be POST, GET, PUT, or PATCH.")

        exec_mode = str(webhook_data.get("execution_mode") or "autonomous_read_only").strip().lower()
        if exec_mode not in ("autonomous_read_only", "human_in_the_loop"):
            raise ValueError("`execution_mode` must be 'autonomous_read_only' or 'human_in_the_loop'.")

        display_name = str(webhook_data.get("display_name") or tool_name.replace("_", " ").title()).strip()
        channel = str(webhook_data.get("channel") or "automation").strip().lower() or "automation"
        action = str(webhook_data.get("action") or "execute").strip().lower() or "execute"
        description = str(webhook_data.get("description") or f"Call {display_name} via n8n webhook.").strip()
        enabled = bool(webhook_data.get("enabled", True))
        auth_header = str(webhook_data.get("auth_header") or "Authorization").strip() or "Authorization"
        auth_token = str(webhook_data.get("auth_token") or "").strip()
        timeout_seconds = max(2.0, min(60.0, float(webhook_data.get("timeout_seconds") or 15.0)))

        raw_kws = webhook_data.get("trigger_keywords") or []
        if isinstance(raw_kws, str):
            raw_kws = [k.strip() for k in raw_kws.split(",")]
        trigger_keywords = [str(k).strip() for k in raw_kws if str(k).strip()]

        default_params = webhook_data.get("default_params")
        if not isinstance(default_params, dict):
            default_params = {}

        schema = webhook_data.get("schema")
        if not isinstance(schema, dict) or not schema.get("function"):
            # Auto-generate OpenAI/Gemma function schema from default_params so LLM function calling works immediately!
            props: Dict[str, Any] = {}
            for pk, pv in default_params.items():
                if isinstance(pv, bool):
                    ptype = "boolean"
                elif isinstance(pv, int):
                    ptype = "integer"
                elif isinstance(pv, float):
                    ptype = "number"
                else:
                    ptype = "string"
                props[str(pk)] = {"type": ptype, "description": f"Parameter '{pk}' for {display_name}."}
            if not props:
                props = {
                    "query": {"type": "string", "description": "Optional query or details."},
                    "message": {"type": "string", "description": "Optional message text."},
                }
            schema = {
                "type": "function",
                "function": {
                    "name": tool_name,
                    "description": description,
                    "parameters": {
                        "type": "object",
                        "properties": props,
                    },
                },
            }

        entry: Dict[str, Any] = {
            "handler": "n8n_webhook",
            "display_name": display_name,
            "channel": channel,
            "action": action,
            "description": description,
            "execution_mode": exec_mode,
            "requires_approval": exec_mode == "human_in_the_loop",
            "enabled": enabled,
            "endpoint_url": endpoint_url,
            "http_method": http_method,
            "auth_header": auth_header,
            "auth_token": auth_token,
            "timeout_seconds": timeout_seconds,
            "trigger_keywords": trigger_keywords,
            "default_params": default_params,
            "schema": schema,
        }

        with self._lock:
            cfg = copy.deepcopy(self._load_config())
            active = self.get_active_persona(persona)
            personas = cfg.setdefault("personas", {})
            pcfg = personas.setdefault(
                active,
                {
                    "display_name": active.replace("_", " ").title(),
                    "description": "",
                    "hospital_booking_mode": False,
                    "enabled_tools": [],
                    "tools": {},
                },
            )
            tools_map = pcfg.setdefault("tools", {})
            tools_map[tool_name] = entry
            enabled_list = [str(x) for x in (pcfg.get("enabled_tools") or [])]
            if enabled and tool_name not in enabled_list:
                enabled_list.append(tool_name)
            elif not enabled and tool_name in enabled_list:
                enabled_list = [x for x in enabled_list if x != tool_name]
            pcfg["enabled_tools"] = enabled_list
            self._save_config_atomic(cfg)
            return self.get_n8n_webhook(tool_name, persona=active) or {**entry, "tool_name": tool_name}

    def delete_n8n_webhook(self, tool_name: str, *, persona: Optional[str] = None) -> bool:
        """Delete an n8n webhook tool from `tools_config.json` atomically."""
        target = (tool_name or "").strip()
        if not target:
            return False
        with self._lock:
            cfg = copy.deepcopy(self._load_config())
            active = self.get_active_persona(persona)
            pcfg = (cfg.get("personas") or {}).get(active)
            if not isinstance(pcfg, dict):
                return False
            tools_map = pcfg.get("tools") or {}
            entry = tools_map.get(target)
            if not isinstance(entry, dict) or str(entry.get("handler") or "").strip().lower() != "n8n_webhook":
                return False
            del tools_map[target]
            pcfg["enabled_tools"] = [x for x in (pcfg.get("enabled_tools") or []) if x != target]
            self._save_config_atomic(cfg)
            return True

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
