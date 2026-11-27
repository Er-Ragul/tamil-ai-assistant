"""Local model downloader, cache verifier, and runtime status tracker."""

from __future__ import annotations

import logging
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil
from huggingface_hub import hf_hub_download

from app.config import Settings, get_settings
from app.models.registry import MODEL_SPECS, ModelSpec, ModelStatus

logger = logging.getLogger(__name__)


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
    """Manages verification, local caching, downloading, and status reporting for all 4 models."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.RLock()
        self._states: Dict[str, ModelRuntimeState] = {}
        for model_id in MODEL_SPECS:
            self._states[model_id] = ModelRuntimeState()
        self.refresh_disk_status()

    def get_model_dir(self, model_id: str) -> Path:
        spec = self._get_spec(model_id)
        return self.settings.resolved_model_cache_dir / spec.local_subdir

    def _get_spec(self, model_id: str) -> ModelSpec:
        if model_id not in MODEL_SPECS:
            raise KeyError(f"Unknown model id: {model_id}. Allowed: {list(MODEL_SPECS.keys())}")
        return MODEL_SPECS[model_id]

    def verify_files(self, model_id: str) -> tuple[bool, List[str], int]:
        """Verify all required files exist locally and are non-empty."""
        spec = self._get_spec(model_id)
        model_dir = self.get_model_dir(model_id)
        missing: List[str] = []
        total_bytes = 0

        for fspec in spec.files:
            fpath = model_dir / fspec.filename
            if fpath.is_file() and fpath.stat().st_size > 0:
                total_bytes += fpath.stat().st_size
            elif fspec.required:
                missing.append(fspec.filename)

        # For Gemma GGUF, also accept any local gemma-4-E2B*.gguf quantization (e.g. Q3_K_S for 4GB RAM)
        if model_id == "gemma_llm" and missing and model_dir.is_dir():
            ggufs = sorted(model_dir.glob("*gemma*4*E2B*.gguf")) + sorted(model_dir.glob("*gemma*4*e2b*.gguf"))
            if ggufs:
                missing = []
                total_bytes = sum(p.stat().st_size for p in set(ggufs))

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
                    # Downloaded on disk; ready to load lazily (or ready for browser serving)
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
        with self._lock:
            state = self._states[model_id]
            if status is not None:
                state.status = status
            if loaded_in_memory is not None:
                state.loaded_in_memory = loaded_in_memory
            state.error = error
            if extra is not None:
                state.extra.update(extra)

    def ensure_downloaded(self, model_id: str, force: bool = False) -> Path:
        """Download exact pinned files from Hugging Face into local cache if missing."""
        spec = self._get_spec(model_id)
        model_dir = self.get_model_dir(model_id)
        model_dir.mkdir(parents=True, exist_ok=True)

        ok, missing, _ = self.verify_files(model_id)
        if ok and not force:
            logger.info("Model %s already cached at %s", model_id, model_dir)
            self.refresh_disk_status()
            return model_dir

        self.set_runtime_state(model_id, status=ModelStatus.DOWNLOADING, error=None)
        logger.info(
            "Downloading %s (%s @ %s) into %s",
            model_id,
            spec.repo_id,
            spec.revision,
            model_dir,
        )

        try:
            for fspec in spec.files:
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
                    logger.warning("Optional file %s skipped for %s: %s", fspec.filename, model_id, file_err)

            ok_after, missing_after, total_bytes = self.verify_files(model_id)
            if not ok_after:
                raise RuntimeError(
                    f"Download incomplete for {model_id}; missing required files: {missing_after}"
                )

            with self._lock:
                st = self._states[model_id]
                st.downloaded = True
                st.missing_files = []
                st.downloaded_bytes = total_bytes
                st.local_dir = str(model_dir)
                st.error = None
                st.status = ModelStatus.READY if model_id == "silero_vad" else ModelStatus.LOADING

            return model_dir
        except Exception as exc:
            logger.exception("Failed to download model %s", model_id)
            self.set_runtime_state(
                model_id,
                status=ModelStatus.ERROR,
                error=f"Download failed for {spec.repo_id}: {exc}",
            )
            raise

    def check_llama_cpp_installation(self) -> Dict[str, Any]:
        """Check whether llama-server exists locally and whether Gemma 4 E2B GGUF is cached."""
        runtime_bin = self.settings.project_root / "runtime" / "llama.cpp" / "llama-server"
        path_bin = shutil.which("llama-server")
        found_bin = str(runtime_bin) if runtime_bin.is_file() else path_bin
        ok_weights, missing_weights, weight_bytes = self.verify_files("gemma_llm")
        model_dir = self.get_model_dir("gemma_llm")
        gguf_files = [str(p) for p in sorted(model_dir.glob("*.gguf"))] if model_dir.is_dir() else []

        return {
            "llama_server_installed": found_bin is not None,
            "llama_server_path": found_bin,
            "weights_cached": ok_weights,
            "gguf_files": gguf_files,
            "weights_size_mb": round(weight_bytes / (1024 * 1024), 2),
            "missing_files": missing_weights,
            "expected_model_id": self.settings.llama_cpp_model,
            "endpoint": self.settings.llama_cpp_base_url,
            "setup_instructions": (
                "Install llama.cpp (llama-server) and start Gemma 4 E2B locally:\n"
                f"  llama-server -m {model_dir / 'gemma-4-E2B-it-Q4_0.gguf'} "
                f"--alias {self.settings.llama_cpp_model} --host 127.0.0.1 --port 8080 "
                f"-c {self.settings.llm_context_length} --threads {self.settings.ort_num_threads}"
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
            for model_id, spec in MODEL_SPECS.items():
                st = self._states[model_id]
                status_val = st.status.value
                extra = dict(st.extra)

                if model_id == "gemma_llm":
                    llama_info = self.check_llama_cpp_installation()
                    extra.update(llama_info)
                    if llm_health is not None:
                        extra["server_reachable"] = llm_health.get("reachable", False)
                        extra["server_models"] = llm_health.get("models", [])
                        if llm_health.get("reachable") and llm_health.get("model_available"):
                            status_val = ModelStatus.READY.value
                        elif llm_health.get("reachable") and not llm_health.get("model_available"):
                            status_val = ModelStatus.ERROR.value
                            st_error = (
                                f"llama.cpp server is running, but {self.settings.llama_cpp_model} "
                                "is not loaded."
                            )
                        elif not llama_info["weights_cached"]:
                            status_val = ModelStatus.NOT_DOWNLOADED.value
                            st_error = st.error
                        else:
                            status_val = ModelStatus.ERROR.value
                            st_error = (
                                "Gemma 4 E2B weights are cached, but llama-server is not running "
                                f"at {self.settings.llama_cpp_base_url}."
                            )
                    else:
                        st_error = st.error
                else:
                    st_error = st.error
                    if st.downloaded and not st.loaded_in_memory and status_val == ModelStatus.NOT_DOWNLOADED.value:
                        # Cached on disk, waiting for lazy load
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
