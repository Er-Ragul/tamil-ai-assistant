"""Host Linux Bluetooth HFP (Hands-Free Unit) audio bridge over PipeWire / BlueZ.

Turns the Debian PC (with TP-Link UB500 / BlueZ + PipeWire WirePlumber `hfp_hf`)
into a pure-digital Bluetooth Hands-Free headset for any paired Android phone:

How PipeWire `audio-gateway` (Phone -> PC) works:
- When a paired Android phone answers a SIM call over Bluetooth HFP (`audio-gateway` profile),
  PipeWire exposes the phone's incoming caller audio (`bluez_input.<MAC>.*`) as an audio
  output stream targeting a PC sink, and the phone's cellular uplink (`bluez_output.<MAC>.*`)
  as an audio input stream reading from a PC source!
- We create two dedicated zero-latency PipeWire virtual null sinks:
    1. `tamil_ai_from_caller` -> receives `bluez_input.*` (caller voice); `parec` reads
       `tamil_ai_from_caller.monitor` (16 kHz mono PCM16) into Silero VAD + Parakeet STT.
    2. `tamil_ai_to_caller`   -> `pacat` writes Ninada TTS (16 kHz mono PCM16) into it;
       `tamil_ai_to_caller.monitor` feeds directly into `bluez_output.*` (caller's ear!).
- Zero PC mic bleed, zero speakerphone echo, 100% digital audio in both directions!
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Deque, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

VIRTUAL_RX_SINK = "tamil_ai_from_caller"
VIRTUAL_TX_SINK = "tamil_ai_to_caller"


def local_pipewire_env() -> Dict[str, str]:
    """Build an env dict pointing strictly to the local PipeWire Pulse socket (ignoring remote RDP PULSE_SERVER)."""
    env = dict(os.environ)
    uid = os.getuid()
    local_sock = f"/run/user/{uid}/pulse/native"
    if os.path.exists(local_sock):
        env["PULSE_SERVER"] = f"unix:{local_sock}"
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{uid}")
    return env


def _run_cmd(args: List[str], *, env: Optional[Dict[str, str]] = None, timeout: float = 3.0) -> Tuple[int, str]:
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
        return proc.returncode, (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
    except Exception as exc:
        return 1, str(exc)


def ensure_virtual_hfp_sinks() -> Tuple[bool, str, str]:
    """Ensure PipeWire virtual sinks `tamil_ai_from_caller` and `tamil_ai_to_caller` exist."""
    if not shutil.which("pactl"):
        return False, "", ""
    env = local_pipewire_env()
    rc, out = _run_cmd(["pactl", "list", "short", "sinks"], env=env)
    existing = out if rc == 0 else ""

    for sink_name, desc in (
        (VIRTUAL_RX_SINK, "TamilVoiceAI-From-Caller"),
        (VIRTUAL_TX_SINK, "TamilVoiceAI-To-Caller"),
    ):
        if sink_name not in existing:
            rc_load, err = _run_cmd(
                [
                    "pactl",
                    "load-module",
                    "module-null-sink",
                    f"sink_name={sink_name}",
                    f"sink_properties=device.description={desc}",
                    "rate=16000",
                    "channels=1",
                    "channel_map=mono",
                ],
                env=env,
            )
            if rc_load == 0:
                logger.info("Created PipeWire virtual HFP sink: %s", sink_name)
            else:
                logger.warning("Failed creating PipeWire virtual sink %s: %s", sink_name, err)

    rc2, out2 = _run_cmd(["pactl", "list", "short", "sinks"], env=env)
    ok = rc2 == 0 and VIRTUAL_RX_SINK in out2 and VIRTUAL_TX_SINK in out2
    return ok, f"{VIRTUAL_RX_SINK}.monitor", VIRTUAL_TX_SINK


def route_bluez_hfp_streams_to_virtual_sinks() -> Dict[str, Any]:
    """Ensure any active PipeWire `bluez_input.*` / `bluez_output.*` streams link ONLY to our virtual HFP sinks."""
    env = local_pipewire_env()
    linked_rx = False
    linked_tx = False
    if not shutil.which("pw-link"):
        return {"linked_rx": False, "linked_tx": False}

    rc_out, out_ports = _run_cmd(["pw-link", "-o"], env=env)
    rc_in, in_ports = _run_cmd(["pw-link", "-i"], env=env)
    if rc_out != 0 or rc_in != 0:
        return {"linked_rx": False, "linked_tx": False}

    outputs = [p.strip() for p in out_ports.splitlines() if p.strip()]
    inputs = [p.strip() for p in in_ports.splitlines() if p.strip()]

    # Find our virtual sink ports
    rx_in_ports = [p for p in inputs if p.startswith(f"{VIRTUAL_RX_SINK}:playback")]
    tx_mon_ports = [p for p in outputs if p.startswith(f"{VIRTUAL_TX_SINK}:monitor")]

    # Find phone Bluetooth HFP Audio Gateway stream ports
    bt_caller_out = [p for p in outputs if "bluez_input." in p]
    bt_uplink_in = [p for p in inputs if "bluez_output." in p]

    # Disconnect any accidental physical PC mic (`alsa_input.*`) -> `bluez_output.*` link so caller hears ONLY AI!
    if bt_uplink_in:
        rc_links, links_out = _run_cmd(["pw-link", "-l"], env=env)
        if rc_links == 0:
            current_src = ""
            for raw_line in links_out.splitlines():
                line = raw_line.rstrip()
                if not line.startswith(" ") and line:
                    current_src = line.strip()
                elif "|->" in line:
                    dst = line.split("|->", 1)[1].strip()
                    if "bluez_output." in dst and VIRTUAL_TX_SINK not in current_src:
                        _run_cmd(["pw-link", "-d", current_src, dst], env=env)
                        logger.info("Disconnected non-AI mic link %s -> %s", current_src, dst)
                    if "bluez_input." in current_src and VIRTUAL_RX_SINK not in dst:
                        _run_cmd(["pw-link", "-d", current_src, dst], env=env)

    # Link caller voice (`bluez_input.*`) -> `tamil_ai_from_caller`
    for b_out in bt_caller_out:
        for v_in in rx_in_ports:
            _run_cmd(["pw-link", b_out, v_in], env=env)
            linked_rx = True

    # Link AI voice (`tamil_ai_to_caller:monitor_*`) -> caller ear (`bluez_output.*`)
    for v_mon in tx_mon_ports:
        for b_in in bt_uplink_in:
            _run_cmd(["pw-link", v_mon, b_in], env=env)
            linked_tx = True

    if linked_rx or linked_tx:
        logger.debug(
            "PipeWire pw-link HFP bridge wired: caller_rx=%s (%s) | ai_tx=%s (%s)",
            linked_rx,
            bt_caller_out,
            linked_tx,
            bt_uplink_in,
        )

    return {
        "linked_rx": linked_rx,
        "linked_tx": linked_tx,
        "bt_caller_out": bt_caller_out,
        "bt_uplink_in": bt_uplink_in,
    }


def list_pipewire_bluetooth_nodes(device_hint: str = "") -> Dict[str, Any]:
    """Inspect local PipeWire for `bluez_card.*`, direct bluez nodes, and our virtual HFP sinks."""
    env = local_pipewire_env()
    hint = device_hint.strip().lower().replace(":", "_")

    cards: List[str] = []
    sources: List[str] = []
    sinks: List[str] = []
    virtual_sinks_ready = False

    if shutil.which("pactl"):
        rc_c, out_c = _run_cmd(["pactl", "list", "short", "cards"], env=env)
        if rc_c == 0:
            for line in out_c.splitlines():
                parts = line.split("\t")
                if len(parts) >= 2 and "bluez_card." in parts[1]:
                    cards.append(parts[1].strip())

        rc_src, out_src = _run_cmd(["pactl", "list", "short", "sources"], env=env)
        if rc_src == 0:
            for line in out_src.splitlines():
                parts = line.split("\t")
                if len(parts) >= 2:
                    name = parts[1].strip()
                    if ("bluez_input." in name or "bluez_source." in name) and not name.endswith(".monitor"):
                        sources.append(name)

        rc_snk, out_snk = _run_cmd(["pactl", "list", "short", "sinks"], env=env)
        if rc_snk == 0:
            virtual_sinks_ready = VIRTUAL_RX_SINK in out_snk and VIRTUAL_TX_SINK in out_snk
            for line in out_snk.splitlines():
                parts = line.split("\t")
                if len(parts) >= 2:
                    name = parts[1].strip()
                    if "bluez_output." in name or "bluez_sink." in name:
                        sinks.append(name)

    def _pick(items: List[str]) -> Optional[str]:
        if not items:
            return None
        if hint:
            for it in items:
                if hint in it.lower():
                    return it
        return items[0]

    picked_card = _pick(cards)
    picked_source = _pick(sources) or (f"{VIRTUAL_RX_SINK}.monitor" if virtual_sinks_ready else None)
    picked_sink = _pick(sinks) or (VIRTUAL_TX_SINK if virtual_sinks_ready else None)

    return {
        "cards": cards,
        "sources": sources,
        "sinks": sinks,
        "virtual_sinks_ready": virtual_sinks_ready,
        "selected_card": picked_card,
        "selected_source": picked_source,
        "selected_sink": picked_sink,
        "hfp_audio_ready": bool(picked_card and picked_source and picked_sink),
    }


def ensure_card_audio_gateway_profile(card_name: str) -> bool:
    """Ensure a paired phone's PipeWire bluez_card uses `audio-gateway` (HFP HF)."""
    if not card_name or not shutil.which("pactl"):
        return False
    env = local_pipewire_env()
    for profile in ("audio-gateway", "headset-audio-gateway", "handsfree_head_unit"):
        rc, _ = _run_cmd(["pactl", "set-card-profile", card_name, profile], env=env)
        if rc == 0:
            return True
    return False


def _has_bluetooth_hci() -> bool:
    """Fast (<0.1 ms) sysfs check for any physical/USB Bluetooth HCI controller."""
    bt_dir = "/sys/class/bluetooth"
    try:
        return os.path.isdir(bt_dir) and any(name.startswith("hci") for name in os.listdir(bt_dir))
    except OSError:
        return False


def get_bluetooth_status(device_hint: str = "") -> Dict[str, Any]:
    """Return Bluetooth HCI adapter state, paired Android devices, and PipeWire HFP audio nodes."""
    adapter: Dict[str, Any] = {
        "present": False,
        "powered": False,
        "discoverable": False,
        "pairable": False,
        "alias": "",
        "hfp_hf_supported": False,
    }
    paired_devices: List[Dict[str, Any]] = []

    if not _has_bluetooth_hci():
        return {
            "adapter": adapter,
            "devices": paired_devices,
            "pipewire": {
                "cards": [],
                "sources": [],
                "sinks": [],
                "virtual_sinks_ready": False,
                "selected_card": None,
                "selected_source": None,
                "selected_sink": None,
                "hfp_audio_ready": False,
            },
            "ready_for_calls": False,
        }

    if shutil.which("bluetoothctl"):
        rc, show_out = _run_cmd(["bluetoothctl", "show"])
        if rc == 0 and "Controller " in show_out:
            adapter["present"] = True
            for line in show_out.splitlines():
                s = line.strip()
                if s.startswith("Alias:"):
                    adapter["alias"] = s.split(":", 1)[1].strip()
                elif s.startswith("Powered:"):
                    adapter["powered"] = "yes" in s.lower()
                elif s.startswith("Discoverable:"):
                    adapter["discoverable"] = "yes" in s.lower()
                elif s.startswith("Pairable:"):
                    adapter["pairable"] = "yes" in s.lower()
                elif "0000111e-" in s.lower() or "handsfree (" in s.lower():
                    adapter["hfp_hf_supported"] = True

        if adapter["present"]:
            rc_d, dev_out = _run_cmd(["bluetoothctl", "devices"])
            if rc_d == 0:
                for line in dev_out.splitlines():
                    s = line.strip()
                    if not s.startswith("Device "):
                        continue
                    parts = s.split(" ", 2)
                    if len(parts) < 3:
                        continue
                    mac, name = parts[1].strip(), parts[2].strip()
                    rc_i, info_out = _run_cmd(["bluetoothctl", "info", mac])
                    connected = "Connected: yes" in info_out if rc_i == 0 else False
                    paired = "Paired: yes" in info_out if rc_i == 0 else False
                    paired_devices.append({
                        "mac": mac,
                        "name": name,
                        "paired": paired,
                        "connected": connected,
                    })

    pw_nodes = list_pipewire_bluetooth_nodes(device_hint=device_hint)
    return {
        "adapter": adapter,
        "devices": paired_devices,
        "pipewire": pw_nodes,
        "ready_for_calls": bool(
            adapter["present"]
            and adapter["powered"]
            and (pw_nodes["hfp_audio_ready"] or any(d["connected"] for d in paired_devices))
        ),
    }


def enable_bluetooth_pairing_mode(alias: str = "TamilVoiceAI-BT") -> Dict[str, Any]:
    """Turn on power, pairable, and discoverable so the user can pair their Android phone."""
    if not shutil.which("bluetoothctl"):
        return {"ok": False, "error": "bluetoothctl is not installed on this host."}
    _run_cmd(["bluetoothctl", "power", "on"])
    if alias:
        _run_cmd(["bluetoothctl", "system-alias", alias])
    _run_cmd(["bluetoothctl", "pairable", "on"])
    _run_cmd(["bluetoothctl", "discoverable-timeout", "0"])
    _run_cmd(["bluetoothctl", "discoverable", "on"])
    return {"ok": True, "status": get_bluetooth_status()}


@dataclass
class HostBluetoothHfpBridge:
    """Full-duplex async PipeWire (`parec` + `pacat` + `pw-link`) bridge to a paired Android phone over Bluetooth HFP."""

    on_caller_pcm16: Callable[[bytes], Awaitable[None]]
    device_hint: str = ""
    sample_rate: int = 16000
    source_name: Optional[str] = None
    sink_name: Optional[str] = None
    _rec_proc: Optional[asyncio.subprocess.Process] = None
    _play_proc: Optional[asyncio.subprocess.Process] = None
    _read_task: Optional[asyncio.Task[None]] = None
    _play_task: Optional[asyncio.Task[None]] = None
    _relink_task: Optional[asyncio.Task[None]] = None
    _prev_default_sink: Optional[str] = None
    _prev_default_source: Optional[str] = None
    _tx_frames: Deque[bytes] = field(default_factory=deque, repr=False)
    _tx_remainder: bytes = field(default=b"", repr=False)
    _tx_was_idle: bool = True
    _running: bool = False

    @property
    def frame_ms(self) -> int:
        return 20

    @property
    def frame_bytes(self) -> int:
        # 20 ms mono int16 PCM frame (640 bytes @ 16 kHz)
        return max(320, int(round(self.sample_rate * 0.020)) * 2)

    @property
    def queued_duration_s(self) -> float:
        """Exact remaining queued AI speech duration (in seconds) waiting to play out over Bluetooth HFP."""
        return len(self._tx_frames) * 0.020

    @property
    def is_tx_playing(self) -> bool:
        return bool(self._tx_frames)

    def clear_tx_queue(self) -> None:
        """Immediately flush pending AI speech frames (e.g., on barge-in or turn cancel)."""
        self._tx_frames.clear()
        self._tx_remainder = b""
        self._tx_was_idle = True

    @property
    def is_active(self) -> bool:
        return self._running and self._play_proc is not None and self._rec_proc is not None

    async def start(self, *, wait_timeout_s: float = 4.0) -> bool:
        """Prepare PipeWire virtual HFP sinks, route `bluez_input`/`bluez_output`, and start `parec` + `pacat`."""
        if self._running:
            return True
        if not shutil.which("parec") or not shutil.which("pacat"):
            logger.warning("parec/pacat not found; cannot start host Bluetooth HFP bridge.")
            return False

        # Fast-check: skip immediately if no phone is connected over Bluetooth
        bt_status = get_bluetooth_status(self.device_hint)
        nodes = bt_status["pipewire"]
        any_connected = any(d.get("connected") for d in bt_status["devices"])
        if not nodes["cards"] and not any_connected:
            logger.info("No Bluetooth phone connected; skipping HostBluetoothHfpBridge (using app_ws fallback).")
            return False

        if nodes["selected_card"]:
            ensure_card_audio_gateway_profile(nodes["selected_card"])

        ok_virt, virt_source, virt_sink = ensure_virtual_hfp_sinks()
        if not ok_virt:
            logger.warning("Could not initialize PipeWire virtual HFP sinks.")
            return False

        env = local_pipewire_env()
        # Temporarily set defaults to our virtual HFP sinks so PipeWire automatically connects
        # incoming `bluez_input.*` (caller) -> `tamil_ai_from_caller` and `bluez_output.*` <- `tamil_ai_to_caller.monitor`
        rc_s, prev_s = _run_cmd(["pactl", "get-default-sink"], env=env)
        rc_i, prev_i = _run_cmd(["pactl", "get-default-source"], env=env)
        if rc_s == 0 and prev_s.strip() not in (VIRTUAL_RX_SINK, VIRTUAL_TX_SINK):
            self._prev_default_sink = prev_s.strip()
        if rc_i == 0 and VIRTUAL_TX_SINK not in prev_i.strip() and VIRTUAL_RX_SINK not in prev_i.strip():
            self._prev_default_source = prev_i.strip()

        _run_cmd(["pactl", "set-default-sink", VIRTUAL_RX_SINK], env=env)
        _run_cmd(["pactl", "set-default-source", f"{VIRTUAL_TX_SINK}.monitor"], env=env)

        self.source_name = virt_source
        self.sink_name = virt_sink

        # Wait briefly for Android Telecom to bring up the Bluetooth HFP SCO stream ports & link them explicitly
        deadline = asyncio.get_event_loop().time() + min(wait_timeout_s, 3.0)
        link_info = route_bluez_hfp_streams_to_virtual_sinks()
        while not (link_info["linked_rx"] and link_info["linked_tx"]) and asyncio.get_event_loop().time() < deadline:
            await asyncio.sleep(0.25)
            link_info = route_bluez_hfp_streams_to_virtual_sinks()

        try:
            self._rec_proc = await asyncio.create_subprocess_exec(
                "parec",
                "--raw",
                f"--rate={self.sample_rate}",
                "--channels=1",
                "--format=s16le",
                "--latency-msec=40",
                f"--device={self.source_name}",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                env=env,
            )
            self._play_proc = await asyncio.create_subprocess_exec(
                "pacat",
                "--playback",
                "--raw",
                f"--rate={self.sample_rate}",
                "--channels=1",
                "--format=s16le",
                "--latency-msec=80",
                f"--device={self.sink_name}",
                stdin=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                env=env,
            )
            self._tx_frames.clear()
            self._tx_remainder = b""
            self._tx_was_idle = True
            self._running = True
            self._read_task = asyncio.create_task(self._capture_loop())
            self._play_task = asyncio.create_task(self._playback_loop())
            self._relink_task = asyncio.create_task(self._relink_watcher())
            logger.info(
                "HostBluetoothHfpBridge ACTIVE: caller RX=%s | AI TX=%s @ %dHz (paced 20ms pump, pw-link=%s)",
                self.source_name,
                self.sink_name,
                self.sample_rate,
                link_info,
            )
            return True
        except Exception as exc:
            logger.exception("Failed starting HostBluetoothHfpBridge: %s", exc)
            await self.stop()
            return False

    async def _relink_watcher(self) -> None:
        """Keep `bluez_input`/`bluez_output` cleanly linked to our virtual HFP sinks during the call."""
        try:
            for _ in range(12):
                if not self._running:
                    break
                await asyncio.sleep(0.5)
                info = await asyncio.to_thread(route_bluez_hfp_streams_to_virtual_sinks)
                if info["linked_rx"] and info["linked_tx"]:
                    # Re-check periodically in case Android toggles SCO
                    await asyncio.sleep(2.5)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def _capture_loop(self) -> None:
        assert self._rec_proc is not None and self._rec_proc.stdout is not None
        frame_bytes = 1024  # 32 ms @ 16 kHz mono PCM16 (exact Silero VAD frame size)
        try:
            while self._running:
                chunk = await self._rec_proc.stdout.read(frame_bytes)
                if not chunk:
                    break
                await self.on_caller_pcm16(chunk)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("HostBluetoothHfpBridge capture loop ended: %s", exc)

    async def _playback_loop(self) -> None:
        """Continuous real-time 20 ms paced TX pump feeding `pacat`.

        Keeps the PipeWire -> BlueZ HFP SCO uplink continuously clocked (digital silence when idle,
        paced speech frames when speaking) so PipeWire never underruns, corks, drops syllables, or
        clips the opening word of an AI turn.
        """
        assert self._play_proc is not None and self._play_proc.stdin is not None
        fbytes = self.frame_bytes
        silence_frame = b"\x00" * fbytes
        tick_s = 0.020
        loop = asyncio.get_running_loop()
        next_tick = loop.time()
        try:
            while self._running:
                if self._tx_frames:
                    frame = self._tx_frames.popleft()
                elif self._tx_remainder:
                    frame = self._tx_remainder.ljust(fbytes, b"\x00")
                    self._tx_remainder = b""
                    self._tx_was_idle = True
                else:
                    frame = silence_frame
                    self._tx_was_idle = True

                self._play_proc.stdin.write(frame)
                await self._play_proc.stdin.drain()

                next_tick += tick_s
                now = loop.time()
                delay = next_tick - now
                if delay > 0.0:
                    await asyncio.sleep(delay)
                elif delay < -0.10:
                    # Resync clock if the event loop stalled briefly
                    next_tick = now
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("HostBluetoothHfpBridge playback pump ended: %s", exc)

    def enqueue_pcm16(self, pcm16_16k_bytes: bytes) -> int:
        """Queue 16 kHz mono PCM16 bytes into exact 20 ms frames for smooth real-time HFP playout."""
        if not pcm16_16k_bytes:
            return 0
        fbytes = self.frame_bytes
        added = 0
        # When waking from silence, prepend 60 ms (3 frames) of clean silence cushion so HFP SCO
        # codec + phone audio pipeline settle before the first spoken syllable.
        if self._tx_was_idle and not self._tx_frames and not self._tx_remainder:
            sil = b"\x00" * fbytes
            for _ in range(3):
                self._tx_frames.append(sil)
            self._tx_was_idle = False
        buf = self._tx_remainder + pcm16_16k_bytes
        offset = 0
        limit = len(buf) - fbytes
        while offset <= limit:
            self._tx_frames.append(buf[offset : offset + fbytes])
            offset += fbytes
            added += 1
        self._tx_remainder = buf[offset:]
        return added

    async def write_pcm16(self, pcm16_16k_bytes: bytes) -> bool:
        """Enqueue 16 kHz mono PCM16 AI voice for smooth real-time paced Bluetooth HFP uplink."""
        if not self._running or self._play_proc is None or self._play_proc.stdin is None:
            return False
        if not pcm16_16k_bytes:
            return True
        self.enqueue_pcm16(pcm16_16k_bytes)
        return True

    async def stop(self) -> None:
        self._running = False
        self.clear_tx_queue()
        for t in (self._read_task, self._play_task, self._relink_task):
            if t is not None and not t.done():
                t.cancel()
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass
        self._read_task = None
        self._play_task = None
        self._relink_task = None

        for proc in (self._rec_proc, self._play_proc):
            if proc is None:
                continue
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    proc.kill()
            except Exception:
                pass
        self._rec_proc = None
        self._play_proc = None

        # Restore previous PipeWire default sink/source cleanly
        env = local_pipewire_env()
        if self._prev_default_sink:
            _run_cmd(["pactl", "set-default-sink", self._prev_default_sink], env=env)
            self._prev_default_sink = None
        if self._prev_default_source:
            _run_cmd(["pactl", "set-default-source", self._prev_default_source], env=env)
            self._prev_default_source = None
        logger.info("HostBluetoothHfpBridge stopped")
