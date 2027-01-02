"""Local model downloader, cache verifier, and runtime status tracker.

Supports switching the active local LLM model (Qwen 3.5 2B, Gemma 4 E2B, or any
custom Hugging Face GGUF repo/quant) via `.env` (`LLM_MODEL` / `LLAMA_CPP_MODEL`)
and automatically downloading missing weights into `MODEL_CACHE_DIR`.
"""

from __future__ import annotations

import argparse
import json
import logging
import shlex
import shutil
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import psutil
from huggingface_hub import HfApi, hf_hub_download

from app.config import Settings, get_settings, reload_env_settings
from app.models.registry import (
    LLM_MODEL_PRESETS,
    MODEL_SPECS,
    ModelFileSpec,
    ModelSpec,
    ModelStatus,
    resolve_llm_model_spec,
)

logger = logging.getLogger(__name__)

_LLM_MODEL_IDS = frozenset({"llm", "gemma_llm", "qwen_llm"})
_STT_MODEL_IDS = frozenset({"tinyasr_stt", "parakeet_tamil_stt", "stt"})
_PREFERRED_QUANT_ORDER = ("Q4_K_M", "Q4_0", "Q4_K_S", "IQ4_NL", "Q5_K_M", "Q3_K_M", "Q8_0")


def _is_model_gguf(filename: str) -> bool:
    low = filename.lower()
    return low.endswith(".gguf") and "mmproj" not in low


def _select_gguf_from_candidates(candidates: List[str], quant_hint: str = "") -> Optional[str]:
    """Pick the best matching non-mmproj GGUF filename from a Hugging Face repo listing."""
    valid = sorted(c for c in candidates if _is_model_gguf(c))
    if not valid:
        return None
    if quant_hint:
        q_low = quant_hint.strip().lower()
        exact = [c for c in valid if q_low in c.lower()]
        if exact:
            # Prefer shortest filename (e.g. Qwen3.5-2B-Q4_K_M.gguf over UD variants unless requested)
            return sorted(exact, key=len)[0]
    for pref in _PREFERRED_QUANT_ORDER:
        matches = [c for c in valid if pref.lower() in c.lower()]
        if matches:
            return sorted(matches, key=len)[0]
    return valid[0]


@dataclass
class ModelRuntimeState:
    status: ModelStatus = ModelStatus.NOT_DOWNLOADED
    downloaded: bool = False
    loaded_in_memory: bool = False
    error: Optional[str] = None
    local_dir: str = ""
    missing_files: List[str] = field(default_factory=list)
    downloaded_bytes: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)


class ModelManager:
    """Manages verification, local caching, downloading, and status reporting for all 4 pipeline models."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._explicit_settings = settings is not None
        self.settings = settings or get_settings()
        self._lock = threading.RLock()
        self._states: Dict[str, ModelRuntimeState] = {}
        for model_id in MODEL_SPECS:
            self._states[model_id] = ModelRuntimeState()
        self.refresh_disk_status()

    @staticmethod
    def canonical_model_id(model_id: str) -> str:
        if model_id in _LLM_MODEL_IDS:
            return "llm"
        if model_id in _STT_MODEL_IDS:
            return "tinyasr_stt"
        return model_id

    def get_active_llm_name(self, model_name: Optional[str] = None) -> str:
        """Resolve the active LLM identifier (explicit override > explicit Settings > live `.env`)."""
        if model_name is not None and model_name.strip():
            alias, _ = resolve_llm_model_spec(model_name)
            return alias
        if self._explicit_settings and (
            "llm_model" in self.settings.model_fields_set
            or "llama_cpp_model" in self.settings.model_fields_set
        ):
            alias, _ = resolve_llm_model_spec(self.settings.llama_cpp_model)
            return alias
        try:
            live = reload_env_settings()
            alias, _ = resolve_llm_model_spec(live.llama_cpp_model)
            return alias
        except Exception:
            alias, _ = resolve_llm_model_spec(self.settings.llama_cpp_model)
            return alias

    def get_active_llm_spec(self, model_name: Optional[str] = None) -> Tuple[str, ModelSpec]:
        active_name = self.get_active_llm_name(model_name)
        return resolve_llm_model_spec(active_name)

    def get_model_dir(self, model_id: str, *, llm_model: Optional[str] = None) -> Path:
        spec = self._get_spec(model_id, llm_model=llm_model)
        return self.settings.resolved_model_cache_dir / spec.local_subdir

    def _get_spec(self, model_id: str, *, llm_model: Optional[str] = None) -> ModelSpec:
        cid = self.canonical_model_id(model_id)
        if cid == "llm":
            _, spec = self.get_active_llm_spec(llm_model)
            return spec
        if cid not in MODEL_SPECS:
            raise KeyError(f"Unknown model id: {model_id}. Allowed: {list(MODEL_SPECS.keys())}")
        return MODEL_SPECS[cid]

    def _find_cached_llm_gguf(self, spec: ModelSpec, model_dir: Path) -> Optional[Path]:
        if not model_dir.is_dir():
            return None
        # 1. Exact required file from spec
        for fspec in spec.files:
            candidate = model_dir / fspec.filename
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate
        # 2. Any matching non-mmproj GGUF in the model's subdir (e.g. alternate quantization)
        ggufs = [p for p in sorted(model_dir.glob("*.gguf")) if _is_model_gguf(p.name) and p.stat().st_size > 0]
        if not ggufs:
            return None
        quant_hint = ""
        if spec.notes.startswith("quant="):
            quant_hint = spec.notes.split("=", 1)[1].strip()
        picked = _select_gguf_from_candidates([p.name for p in ggufs], quant_hint=quant_hint)
        if picked:
            return model_dir / picked
        return ggufs[0]

    def verify_files(self, model_id: str, *, llm_model: Optional[str] = None) -> tuple[bool, List[str], int]:
        """Verify all required files exist locally and are non-empty."""
        cid = self.canonical_model_id(model_id)
        spec = self._get_spec(cid, llm_model=llm_model)
        model_dir = self.get_model_dir(cid, llm_model=llm_model)

        if cid == "llm":
            cached = self._find_cached_llm_gguf(spec, model_dir)
            if cached is not None:
                return (True, [], cached.stat().st_size)
            missing_llm = [f.filename for f in spec.files if f.required] or [f"{spec.repo_id} (*.gguf)"]
            return (False, missing_llm, 0)

        missing: List[str] = []
        total_bytes = 0
        for fspec in spec.files:
            fpath = model_dir / fspec.filename
            if fpath.is_file() and fpath.stat().st_size > 0:
                total_bytes += fpath.stat().st_size
            elif fspec.required:
                missing.append(fspec.filename)

        return (len(missing) == 0, missing, total_bytes)

    def refresh_disk_status(self) -> None:
        """Scan local cache directory without triggering downloads."""
        with self._lock:
            for model_id in MODEL_SPECS:
                state = self._states[model_id]
                model_dir = self.get_model_dir(model_id)
                ok, missing, total_bytes = self.verify_files(model_id)
                state.local_dir = str(model_dir)
                state.downloaded = ok
                state.missing_files = missing
                state.downloaded_bytes = total_bytes

                if state.status in (ModelStatus.DOWNLOADING, ModelStatus.LOADING):
                    continue
                if state.loaded_in_memory:
                    state.status = ModelStatus.READY
                elif ok:
                    if model_id in ("silero_vad",):
                        state.status = ModelStatus.READY
                    elif state.status == ModelStatus.NOT_DOWNLOADED:
                        state.status = ModelStatus.READY if model_id == "silero_vad" else ModelStatus.NOT_DOWNLOADED
                else:
                    if not state.loaded_in_memory and state.status != ModelStatus.ERROR:
                        state.status = ModelStatus.NOT_DOWNLOADED

    def set_runtime_state(
        self,
        model_id: str,
        *,
        status: Optional[ModelStatus] = None,
        loaded_in_memory: Optional[bool] = None,
        error: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        cid = self.canonical_model_id(model_id)
        with self._lock:
            state = self._states[cid]
            if status is not None:
                state.status = status
            if loaded_in_memory is not None:
                state.loaded_in_memory = loaded_in_memory
            state.error = error
            if extra is not None:
                state.extra.update(extra)

    def _resolve_download_files(self, spec: ModelSpec) -> List[ModelFileSpec]:
        if spec.files:
            return list(spec.files)
        # Dynamic Hugging Face GGUF lookup for custom `org/repo` or `org/repo:QUANT` specs
        quant_hint = spec.notes.split("=", 1)[1].strip() if spec.notes.startswith("quant=") else ""
        info = HfApi().model_info(spec.repo_id, revision=spec.revision, files_metadata=True)
        siblings = info.siblings or []
        names = [s.rfilename for s in siblings if getattr(s, "rfilename", None)]
        picked = _select_gguf_from_candidates(names, quant_hint=quant_hint)
        if not picked:
            raise RuntimeError(f"No usable .gguf file found in Hugging Face repository '{spec.repo_id}'.")
        size = next((int(getattr(s, "size", 0) or 0) for s in siblings if s.rfilename == picked), 0)
        return [ModelFileSpec(picked, size, required=True)]

    def ensure_downloaded(
        self,
        model_id: str,
        force: bool = False,
        *,
        llm_model: Optional[str] = None,
    ) -> Path:
        """Download exact pinned (or selected custom GGUF) files from Hugging Face into local cache if missing."""
        cid = self.canonical_model_id(model_id)
        spec = self._get_spec(cid, llm_model=llm_model)
        model_dir = self.get_model_dir(cid, llm_model=llm_model)
        model_dir.mkdir(parents=True, exist_ok=True)

        ok, missing, _ = self.verify_files(cid, llm_model=llm_model)
        if ok and not force:
            logger.info("Model %s (%s) already cached at %s", cid, spec.repo_id, model_dir)
            self.refresh_disk_status()
            return model_dir

        self.set_runtime_state(cid, status=ModelStatus.DOWNLOADING, error=None)
        logger.info(
            "Downloading %s (%s @ %s) into %s",
            cid,
            spec.repo_id,
            spec.revision,
            model_dir,
        )

        try:
            download_files = self._resolve_download_files(spec)
            for fspec in download_files:
                target = model_dir / fspec.filename
                if target.is_file() and target.stat().st_size > 0 and not force:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    downloaded_path = hf_hub_download(
                        repo_id=spec.repo_id,
                        filename=fspec.filename,
                        revision=spec.revision,
                        local_dir=str(model_dir),
                    )
                    logger.info("Cached %s -> %s", fspec.filename, downloaded_path)
                except Exception as file_err:
                    if fspec.required:
                        raise
                    logger.warning("Optional file %s skipped for %s: %s", fspec.filename, cid, file_err)

            ok_after, missing_after, total_bytes = self.verify_files(cid, llm_model=llm_model)
            if not ok_after:
                raise RuntimeError(
                    f"Download incomplete for {cid}; missing required files: {missing_after}"
                )

            with self._lock:
                st = self._states[cid]
                st.downloaded = True
                st.missing_files = []
                st.downloaded_bytes = total_bytes
                st.local_dir = str(model_dir)
                st.error = None
                st.status = ModelStatus.READY if cid == "silero_vad" else ModelStatus.LOADING

            return model_dir
        except Exception as exc:
            logger.exception("Failed to download model %s", cid)
            self.set_runtime_state(
                cid,
                status=ModelStatus.ERROR,
                error=f"Download failed for {spec.repo_id}: {exc}",
            )
            raise

    def resolve_and_ensure_active_llm(
        self,
        *,
        download: bool = True,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Resolve the active LLM from `.env` (auto-downloading if missing when `download=True`)."""
        alias, spec = self.get_active_llm_spec(model_name)
        if download:
            self.ensure_downloaded("llm", llm_model=alias)
        model_dir = self.get_model_dir("llm", llm_model=alias)
        gguf_path = self._find_cached_llm_gguf(spec, model_dir)
        return {
            "alias": alias,
            "display_name": spec.display_name,
            "repo_id": spec.repo_id,
            "revision": spec.revision,
            "model_dir": str(model_dir),
            "gguf_path": str(gguf_path) if gguf_path else "",
            "cached": gguf_path is not None,
        }

    def check_llama_cpp_installation(self, *, llm_model: Optional[str] = None) -> Dict[str, Any]:
        """Check whether llama-server exists locally and whether the active LLM GGUF is cached."""
        runtime_bin = self.settings.project_root / "runtime" / "llama.cpp" / "llama-server"
        path_bin = shutil.which("llama-server")
        found_bin = str(runtime_bin) if runtime_bin.is_file() else path_bin
        active_alias, spec = self.get_active_llm_spec(llm_model)
        ok_weights, missing_weights, weight_bytes = self.verify_files("llm", llm_model=active_alias)
        model_dir = self.get_model_dir("llm", llm_model=active_alias)
        gguf_files = (
            [str(p) for p in sorted(model_dir.glob("*.gguf")) if _is_model_gguf(p.name)]
            if model_dir.is_dir()
            else []
        )
        default_gguf = gguf_files[0] if gguf_files else str(
            model_dir / (spec.files[0].filename if spec.files else "model.gguf")
        )

        return {
            "llama_server_installed": found_bin is not None,
            "llama_server_path": found_bin,
            "weights_cached": ok_weights,
            "gguf_files": gguf_files,
            "weights_size_mb": round(weight_bytes / (1024 * 1024), 2),
            "missing_files": missing_weights,
            "expected_model_id": active_alias,
            "display_name": spec.display_name,
            "repo_id": spec.repo_id,
            "available_presets": list(LLM_MODEL_PRESETS.keys()),
            "endpoint": self.settings.llama_cpp_base_url,
            "setup_instructions": (
                f"Install llama.cpp (llama-server) and start {spec.display_name} locally:\n"
                f"  llama-server -m {default_gguf} "
                f"--alias {active_alias} --host 127.0.0.1 --port 8080 "
                f"-c {self.settings.llm_context_length} --threads {self.settings.ort_num_threads} "
                "--jinja --reasoning off --reasoning-budget 0"
            ),
        }

    def get_memory_snapshot(self) -> Dict[str, Any]:
        """Measure actual process and system memory usage."""
        proc = psutil.Process()
        mem_info = proc.memory_info()
        vm = psutil.virtual_memory()
        return {
            "process_rss_mb": round(mem_info.rss / (1024 * 1024), 2),
            "process_vms_mb": round(mem_info.vms / (1024 * 1024), 2),
            "system_total_mb": round(vm.total / (1024 * 1024), 2),
            "system_available_mb": round(vm.available / (1024 * 1024), 2),
            "system_used_percent": vm.percent,
            "low_memory_mode": self.settings.low_memory_mode,
        }

    def get_all_statuses(self, llm_health: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.refresh_disk_status()
        models_out: Dict[str, Any] = {}
        with self._lock:
            for model_id in MODEL_SPECS:
                spec = self._get_spec(model_id)
                st = self._states[model_id]
                status_val = st.status.value
                extra = dict(st.extra)

                if model_id == "llm":
                    llama_info = self.check_llama_cpp_installation()
                    active_alias = llama_info["expected_model_id"]
                    extra.update(llama_info)
                    if llm_health is not None:
                        extra["server_reachable"] = llm_health.get("reachable", False)
                        extra["server_models"] = llm_health.get("models", [])
                        if llm_health.get("reachable") and llm_health.get("model_available"):
                            status_val = ModelStatus.READY.value
                            st_error = None
                        elif llm_health.get("reachable") and not llm_health.get("model_available"):
                            status_val = ModelStatus.ERROR.value
                            st_error = (
                                f"llama.cpp server is running, but {active_alias} is not loaded "
                                f"(loaded: {llm_health.get('models', [])})."
                            )
                        elif not llama_info["weights_cached"]:
                            status_val = ModelStatus.NOT_DOWNLOADED.value
                            st_error = st.error
                        else:
                            status_val = ModelStatus.ERROR.value
                            st_error = (
                                f"{spec.display_name} weights are cached, but llama-server is not running "
                                f"at {self.settings.llama_cpp_base_url}."
                            )
                    else:
                        st_error = st.error
                else:
                    st_error = st.error
                    if st.downloaded and not st.loaded_in_memory and status_val == ModelStatus.NOT_DOWNLOADED.value:
                        status_val = "ready" if model_id == "silero_vad" else "loading"

                models_out[model_id] = {
                    "id": spec.id,
                    "display_name": spec.display_name,
                    "role": spec.role,
                    "repo_id": spec.repo_id,
                    "revision": spec.revision,
                    "license": spec.license,
                    "runtime": spec.runtime,
                    "status": status_val,
                    "downloaded": st.downloaded,
                    "loaded_in_memory": st.loaded_in_memory,
                    "expected_size_mb": spec.total_required_size_mb,
                    "downloaded_size_mb": round(st.downloaded_bytes / (1024 * 1024), 2),
                    "missing_files": st.missing_files,
                    "error": st_error,
                    "notes": spec.notes,
                    "extra": extra,
                }

        return {
            "models": models_out,
            "memory": self.get_memory_snapshot(),
        }


_manager_instance: Optional[ModelManager] = None


def get_model_manager() -> ModelManager:
    global _manager_instance
    if _manager_instance is None:
        _manager_instance = ModelManager()
    return _manager_instance


def _cli_main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Tamil Voice AI local model resolver & downloader")
    sub = parser.add_subparsers(dest="command", required=True)

    p_resolve = sub.add_parser("resolve-llm", help="Resolve (and optionally download) the active LLM from .env")
    p_resolve.add_argument("--download", action="store_true", help="Auto-download GGUF if missing")
    p_resolve.add_argument("--model", default=None, help="Override LLM model name instead of reading .env")
    p_resolve.add_argument("--format", choices=("json", "shell", "bat"), default="json")

    args = parser.parse_args(argv)
    if args.command == "resolve-llm":
        mgr = get_model_manager()
        info = mgr.resolve_and_ensure_active_llm(download=args.download, model_name=args.model)
        if args.format == "shell":
            print(f"RESOLVED_LLM_ALIAS={shlex.quote(info['alias'])}")
            print(f"RESOLVED_LLM_DISPLAY={shlex.quote(info['display_name'])}")
            print(f"RESOLVED_LLM_GGUF={shlex.quote(info['gguf_path'])}")
        elif args.format == "bat":
            print(f"set RESOLVED_LLM_ALIAS={info['alias']}")
            print(f"set RESOLVED_LLM_DISPLAY={info['display_name']}")
            print(f"set RESOLVED_LLM_GGUF={info['gguf_path']}")
        else:
            print(json.dumps(info, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(_cli_main())
