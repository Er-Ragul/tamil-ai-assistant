"""Automated validation tests for Alpine Linux MinOS 2.0."""

from __future__ import annotations

import json
import subprocess
import sys

from app.config.settings import PROJECT_ROOT


def test_minos_alpine_validator_passes() -> None:
    validator = PROJECT_ROOT / "MinOS" / "scripts" / "validate_minos.py"
    assert validator.is_file()
    res = subprocess.run([sys.executable, str(validator)], capture_output=True, text=True)
    assert res.returncode == 0, f"Alpine MinOS validation failed:\n{res.stdout}\n{res.stderr}"
    assert "PASSED" in res.stdout


def test_minos_alpine_bundle_manifest_has_latest_ai_and_live_env() -> None:
    manifest_path = PROJECT_ROOT / "MinOS" / "bundle_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["os_base"] == "alpine-linux-edge"
    assert manifest["backend_py_count"] >= 25
    assert manifest["live_env_replicated"] is True
    for key in (
        "backend/app/services/state_processor.py",
        "backend/app/config/state_config.py",
        "backend/app/services/bluetooth_hfp_service.py",
        "backend/app/services/cellular_service.py",
        "prompts_default/system_prompt.txt",
        "states_config.json.default",
        "tools_config.json.default",
        ".env.minos",
        "frontend/dist/index.html",
    ):
        assert key in manifest["key_files"], f"Missing latest AI file in Alpine MinOS bundle: {key}"


def test_minos_alpine_openrc_and_installer_support_web_bt_and_disk_install() -> None:
    overlay = PROJECT_ROOT / "MinOS" / "overlay"

    installer = (overlay / "usr/sbin/minos-install").read_text(encoding="utf-8")
    assert "MINOS_ROOT" in installer and "MINOS_DATA" in installer
    assert "grub-install --target=x86_64-efi" in installer
    assert "grub-install --target=i386-pc" in installer

    voice_sh = (overlay / "usr/bin/minos-start-voice-ai.sh").read_text(encoding="utf-8")
    assert "--port 8443" in voice_sh
    assert "libmimalloc" in voice_sh

    llama_sh = (overlay / "usr/bin/minos-start-llama.sh").read_text(encoding="utf-8")
    assert "--host 127.0.0.1" in llama_sh
    assert "--threads-batch" in llama_sh

    bt_rc = (overlay / "etc/init.d/minos-bluetooth").read_text(encoding="utf-8")
    assert "/sys/class/bluetooth/hci*" in bt_rc
