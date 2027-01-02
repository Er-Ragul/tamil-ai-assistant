"""System operations service with two strictly separated execution modes.

Execution Mode 1 — `autonomous_read_only`:
    Pure Python / `psutil` read-only functions that fetch live host metrics
    (date, time, CPU, RAM, disk space) directly with ZERO shell invocation and
    ZERO user confirmation required.

Execution Mode 2 — `human_in_the_loop`:
    Strict two-phase command execution for system commands, directory/file
    operations, and package installations:
      Phase A (`stage_command_approval`): Formulates and stores the exact command
        for a session WITHOUT executing it, returning a clear approval prompt.
      Phase B (`execute_approved_command` / `reject_pending_command`): Executes
        ONLY a previously staged command for that session after explicit user
        consent (voice consent or UI Approve action), or cancels it on denial.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
import difflib
import getpass
import logging
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import threading
import time
import uuid
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import psutil

logger = logging.getLogger(__name__)

EXECUTION_MODE_AUTONOMOUS_READ_ONLY = "autonomous_read_only"
EXECUTION_MODE_HUMAN_IN_THE_LOOP = "human_in_the_loop"

VALID_METRIC_KEYS = ("date", "time", "cpu", "ram", "disk")

CommandCategory = Literal["system_command", "directory_operation", "package_installation"]
ApprovalDecision = Literal["approve", "reject", "repeat", "unrelated"]

_TAMIL_WEEKDAYS = {
    0: "திங்கட்கிழமை",
    1: "செவ்வாய்க்கிழமை",
    2: "புதன்கிழமை",
    3: "வியாழக்கிழமை",
    4: "வெள்ளிக்கிழமை",
    5: "சனிக்கிழமை",
    6: "ஞாயிற்றுக்கிழமை",
}

_CATEGORY_LABELS_TA = {
    "directory_operation": "directory operation",
    "package_installation": "package installation",
    "system_command": "system command",
}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SessionAutomationContext:
    """Session-scoped Linux voice automation memory (tracks cwd, last folder/file, recent paths)."""

    current_user: str = field(default_factory=lambda: getpass.getuser())
    home_dir: str = field(default_factory=lambda: str(Path.home()))
    cwd: str = field(default_factory=lambda: str(Path.home()))
    last_path: Optional[str] = None
    last_command: Optional[str] = None
    recent_paths: List[str] = field(default_factory=list)

    def record_path(self, path: Optional[str]) -> None:
        clean = (path or "").strip().rstrip("/")
        if not clean:
            return
        if clean.startswith("~"):
            clean = str(Path(clean).expanduser())
        self.last_path = clean
        if clean in self.recent_paths:
            self.recent_paths.remove(clean)
        self.recent_paths.insert(0, clean)
        if len(self.recent_paths) > 8:
            self.recent_paths = self.recent_paths[:8]

    def summary_for_llm(self) -> str:
        """Compact live filesystem context block for LLM command formulation."""
        entries: List[str] = []
        try:
            home_p = Path(self.home_dir)
            if home_p.is_dir():
                entries = sorted(p.name for p in home_p.iterdir() if not p.name.startswith("."))[:20]
        except Exception:
            entries = []
        return (
            f"System Context:\n"
            f"- Current Linux user: {self.current_user}\n"
            f"- Home directory: {self.home_dir}\n"
            f"- Working directory: {self.cwd}\n"
            f"- Most recently created/referenced folder or file: {self.last_path or 'none'}\n"
            f"- Last command executed: {self.last_command or 'none'}\n"
            f"- Visible entries in {self.home_dir}: {', '.join(entries) if entries else '(empty)'}"
        )


def extract_target_path_from_command(command: str) -> Optional[str]:
    """Extract the primary filesystem path argument from a shell command (mkdir, ls, rm, df, du, cd, touch)."""
    cmd = (command or "").strip()
    if not cmd:
        return None
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        tokens = cmd.split()
    if not tokens:
        return None
    if tokens[0] == "sudo" and len(tokens) > 1:
        tokens = tokens[1:]
    head = tokens[0].lower()
    if head in ("mkdir", "rmdir", "rm", "ls", "df", "du", "cd", "touch", "cat", "head", "tail", "tree"):
        for tok in reversed(tokens[1:]):
            if tok.startswith("-") or tok in ("|", "&&", "||", ";"):
                continue
            if "/" in tok or tok.startswith("~"):
                return str(Path(tok).expanduser())
    return None


def _resolve_folder_name_in_dir(
    raw_name: str,
    base_dir: str,
    *,
    ctx: Optional[SessionAutomationContext] = None,
    must_exist_fuzzy: bool = False,
) -> str:
    """Resolve a spoken folder/file name inside `base_dir`, with optional fuzzy match for STT typos."""
    name = (raw_name or "").strip().strip("'\"`.,?!")
    if not name:
        return base_dir
    if name.startswith("/") or name.startswith("~"):
        return str(Path(name).expanduser())
    direct = os.path.join(base_dir, name)
    if not must_exist_fuzzy or os.path.exists(direct):
        return direct
    # Try case-insensitive or close fuzzy match against real entries in base_dir (handles STT slips like 'alone' -> 'hello')
    try:
        base_p = Path(base_dir)
        if base_p.is_dir():
            real_names = [p.name for p in base_p.iterdir() if not p.name.startswith(".")]
            for rn in real_names:
                if rn.lower() == name.lower():
                    return os.path.join(base_dir, rn)
            close = difflib.get_close_matches(name.lower(), [r.lower() for r in real_names], n=1, cutoff=0.65)
            if close:
                for rn in real_names:
                    if rn.lower() == close[0]:
                        return os.path.join(base_dir, rn)
    except Exception:
        pass
    if ctx and ctx.last_path and os.path.basename(ctx.last_path).lower() == name.lower():
        return ctx.last_path
    return direct


@dataclass
class SystemMetricsResult:
    ok: bool
    execution_mode: str = EXECUTION_MODE_AUTONOMOUS_READ_ONLY
    requires_approval: bool = False
    requested_metrics: List[str] = field(default_factory=list)
    data: Dict[str, Any] = field(default_factory=dict)
    spoken_summary: str = ""
    duration_ms: float = 0.0
    error: Optional[str] = None

    def to_event_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "tool": "get_system_metrics",
            "execution_mode": self.execution_mode,
            "requires_approval": self.requires_approval,
            "requested_metrics": list(self.requested_metrics),
            "data": self.data,
            "duration_ms": round(self.duration_ms, 2),
            "error": self.error,
        }


@dataclass
class PendingCommandApproval:
    approval_id: str
    session_id: str
    command: str
    action_summary: str
    category: CommandCategory
    working_dir: str
    created_at: float
    expires_at: float
    execution_mode: str = EXECUTION_MODE_HUMAN_IN_THE_LOOP
    requires_approval: bool = True
    status: str = "pending"  # pending | executing | executed | rejected | expired

    @property
    def is_expired(self) -> bool:
        return time.time() > self.expires_at

    def to_event_dict(self) -> Dict[str, Any]:
        return {
            "approval_id": self.approval_id,
            "session_id": self.session_id,
            "command": self.command,
            "action_summary": self.action_summary,
            "category": self.category,
            "working_dir": self.working_dir,
            "execution_mode": self.execution_mode,
            "requires_approval": True,
            "status": self.status,
            "expires_in_seconds": max(0, int(round(self.expires_at - time.time()))),
        }


@dataclass
class CommandExecutionResult:
    ok: bool
    approval_id: str
    command: str
    action_summary: str
    category: CommandCategory
    exit_code: Optional[int]
    stdout: str
    stderr: str
    duration_ms: float
    spoken_summary: str
    display_summary: str = ""
    timed_out: bool = False
    execution_mode: str = EXECUTION_MODE_HUMAN_IN_THE_LOOP
    error: Optional[str] = None

    def to_event_dict(self) -> Dict[str, Any]:
        is_readonly = self.execution_mode == EXECUTION_MODE_AUTONOMOUS_READ_ONLY
        return {
            "ok": self.ok,
            "tool": "execute_readonly_command" if is_readonly else "execute_approved_command",
            "execution_mode": self.execution_mode,
            "requires_approval": not is_readonly,
            "approval_id": self.approval_id,
            "command": self.command,
            "action_summary": self.action_summary,
            "category": self.category,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": self.timed_out,
            "duration_ms": round(self.duration_ms, 2),
            "error": self.error,
        }


# ---------------------------------------------------------------------------
# Mode 1: Autonomous Read-Only System Metric Functions (ZERO shell calls)
# ---------------------------------------------------------------------------

def get_datetime_metrics() -> Dict[str, Any]:
    """Fetch live local date, weekday, time (12h/24h), and timezone."""
    now = datetime.now().astimezone()
    tz_name = now.tzname() or "Local"
    return {
        "date": now.strftime("%Y-%m-%d"),
        "human_date": now.strftime("%d %B %Y").lstrip("0"),
        "day_of_week": now.strftime("%A"),
        "day_of_week_ta": _TAMIL_WEEKDAYS.get(now.weekday(), now.strftime("%A")),
        "time_12h": now.strftime("%I:%M %p").lstrip("0"),
        "time_24h": now.strftime("%H:%M:%S"),
        "hour_24": now.hour,
        "timezone": tz_name,
        "iso": now.isoformat(timespec="seconds"),
    }


def get_cpu_metrics() -> Dict[str, Any]:
    """Fetch live CPU utilization, core counts, load average, and frequency."""
    cpu_pct = float(psutil.cpu_percent(interval=0.1))
    logical = psutil.cpu_count(logical=True) or os.cpu_count() or 1
    physical = psutil.cpu_count(logical=False) or logical
    load_avg: Optional[Tuple[float, float, float]] = None
    try:
        la = os.getloadavg()
        load_avg = (round(la[0], 2), round(la[1], 2), round(la[2], 2))
    except (AttributeError, OSError):
        load_avg = None

    freq_mhz: Optional[float] = None
    try:
        freq = psutil.cpu_freq()
        if freq and freq.current:
            freq_mhz = round(float(freq.current), 1)
    except Exception:
        freq_mhz = None

    return {
        "usage_percent": round(cpu_pct, 1),
        "cores_logical": int(logical),
        "cores_physical": int(physical),
        "load_avg_1m": load_avg[0] if load_avg else None,
        "load_avg_5m": load_avg[1] if load_avg else None,
        "load_avg_15m": load_avg[2] if load_avg else None,
        "freq_mhz": freq_mhz,
        "architecture": platform.machine(),
    }


def get_ram_metrics() -> Dict[str, Any]:
    """Fetch live RAM / virtual memory utilization in GB and percent."""
    vm = psutil.virtual_memory()
    gib = float(1024 ** 3)
    return {
        "total_gb": round(vm.total / gib, 2),
        "used_gb": round(vm.used / gib, 2),
        "available_gb": round(vm.available / gib, 2),
        "free_gb": round(vm.free / gib, 2),
        "usage_percent": round(float(vm.percent), 1),
    }


def get_disk_metrics(path: str = "/") -> Dict[str, Any]:
    """Fetch live disk space usage for `path` (falling back safely to `/`)."""
    target = (path or "/").strip() or "/"
    try:
        resolved = str(Path(target).expanduser())
        if not os.path.exists(resolved):
            resolved = "/"
    except Exception:
        resolved = "/"

    usage = shutil.disk_usage(resolved)
    gib = float(1024 ** 3)
    total_gb = round(usage.total / gib, 2)
    used_gb = round(usage.used / gib, 2)
    free_gb = round(usage.free / gib, 2)
    pct = round((usage.used / float(usage.total)) * 100.0, 1) if usage.total > 0 else 0.0
    return {
        "path": resolved,
        "total_gb": total_gb,
        "used_gb": used_gb,
        "free_gb": free_gb,
        "usage_percent": pct,
    }


def _normalize_requested_metrics(requested: Optional[Sequence[str]]) -> List[str]:
    if not requested:
        return list(VALID_METRIC_KEYS)
    out: List[str] = []
    aliases = {
        "datetime": ("date", "time"),
        "all": VALID_METRIC_KEYS,
        "system": VALID_METRIC_KEYS,
        "status": VALID_METRIC_KEYS,
        "memory": ("ram",),
        "mem": ("ram",),
        "storage": ("disk",),
        "space": ("disk",),
        "processor": ("cpu",),
    }
    for raw in requested:
        key = str(raw or "").strip().lower()
        if not key:
            continue
        if key in aliases:
            for mapped in aliases[key]:
                if mapped not in out:
                    out.append(mapped)
        elif key in VALID_METRIC_KEYS and key not in out:
            out.append(key)
    return out or list(VALID_METRIC_KEYS)


def _time_period_tamil(hour_24: int) -> str:
    if 4 <= hour_24 < 12:
        return "காலை"
    if 12 <= hour_24 < 16:
        return "மதியம்"
    if 16 <= hour_24 < 20:
        return "மாலை"
    return "இரவு"


def _fmt_gb_speech(val: float) -> str:
    """Format GB cleanly for human speech (1 decimal, dropping trailing .0)."""
    r = round(float(val), 1)
    if abs(r - round(r)) < 0.05:
        return str(int(round(r)))
    return f"{r:.1f}"


def _fmt_time_without_ampm(time_12h: str) -> str:
    """Strip trailing AM/PM when Tamil time-of-day (காலை/மதியம்/மாலை/இரவு) is already spoken."""
    return re.sub(r"\s*(?:AM|PM)\s*$", "", (time_12h or "").strip(), flags=re.IGNORECASE)


def format_metrics_for_speech(data: Dict[str, Any], requested: Sequence[str]) -> str:
    """Format live read-only system metrics into crisp, natural spoken Tanglish."""
    req = set(requested)
    parts: List[str] = []

    dt = data.get("datetime")
    if isinstance(dt, dict):
        want_date = "date" in req
        want_time = "time" in req
        period = _time_period_tamil(int(dt.get("hour_24", 12)))
        t_clean = _fmt_time_without_ampm(str(dt.get("time_12h") or ""))
        if want_date and want_time:
            parts.append(
                f"இன்னைக்கு தேதி {dt['human_date']}, {dt['day_of_week_ta']}. இப்போ நேரம் {period} {t_clean} ஆகுது."
            )
        elif want_date:
            parts.append(f"இன்னைக்கு தேதி {dt['human_date']}, {dt['day_of_week_ta']}.")
        elif want_time:
            parts.append(f"இப்போ நேரம் {period} {t_clean} ஆகுது.")

    cpu = data.get("cpu")
    if isinstance(cpu, dict) and "cpu" in req:
        cpu_pct = round(float(cpu["usage_percent"]), 1)
        cpu_str = str(int(round(cpu_pct))) if abs(cpu_pct - round(cpu_pct)) < 0.05 else f"{cpu_pct:.1f}"
        parts.append(
            f"CPU usage இப்போ {cpu_str}% இருக்கு, மொத்தம் {cpu['cores_logical']} cores."
        )

    ram = data.get("ram")
    if isinstance(ram, dict) and "ram" in req:
        parts.append(
            f"RAM மொத்தம் {_fmt_gb_speech(ram['total_gb'])} GB-ல, "
            f"{_fmt_gb_speech(ram['used_gb'])} GB use ஆயிருக்கு, "
            f"{_fmt_gb_speech(ram['available_gb'])} GB free-ஆ இருக்கு."
        )

    disk = data.get("disk")
    if isinstance(disk, dict) and "disk" in req:
        parts.append(
            f"Disk space மொத்தம் {_fmt_gb_speech(disk['total_gb'])} GB-ல, "
            f"{_fmt_gb_speech(disk['used_gb'])} GB use ஆயிருக்கு, "
            f"{_fmt_gb_speech(disk['free_gb'])} GB free-ஆ இருக்கு."
        )

    if not parts:
        return "System metrics இப்போ எடுத்தாச்சுங்க."
    return " ".join(parts)


def fetch_system_metrics(
    requested: Optional[Sequence[str]] = None,
    *,
    path: str = "/",
) -> SystemMetricsResult:
    """Autonomously fetch requested read-only system metrics (zero confirmation required)."""
    t0 = time.perf_counter()
    norm_req = _normalize_requested_metrics(requested)
    data: Dict[str, Any] = {}
    try:
        if "date" in norm_req or "time" in norm_req:
            data["datetime"] = get_datetime_metrics()
        if "cpu" in norm_req:
            data["cpu"] = get_cpu_metrics()
        if "ram" in norm_req:
            data["ram"] = get_ram_metrics()
        if "disk" in norm_req:
            data["disk"] = get_disk_metrics(path=path)

        spoken = format_metrics_for_speech(data, norm_req)
        return SystemMetricsResult(
            ok=True,
            requested_metrics=norm_req,
            data=data,
            spoken_summary=spoken,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )
    except Exception as exc:
        logger.exception("Read-only system metrics fetch failed")
        return SystemMetricsResult(
            ok=False,
            requested_metrics=norm_req,
            data=data,
            spoken_summary="சாரிங்க, system metrics எடுக்க முடியல. கொஞ்சம் கழிச்சு try பண்ணுங்க.",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            error=str(exc),
        )


# ---------------------------------------------------------------------------
# Intent Detection Helpers (Read-Only vs Human-in-the-Loop)
# ---------------------------------------------------------------------------

_COMMAND_EXECUTION_PATTERNS = [
    # Explicit command execution verbs
    re.compile(
        r"\b(run|execute|exec|launch)\s+(a\s+|the\s+|this\s+)?(shell\s+|bash\s+|linux\s+|terminal\s+|system\s+)?(command|cmd)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(run|execute)\s+(`[^`]+`|sudo\b|ls\b|mkdir\b|rmdir\b|rm\b|mv\b|cp\b|touch\b|chmod\b|chown\b|"
        r"apt(?:-get)?\b|pip3?\b|npm\b|yarn\b|pnpm\b|dpkg\b|snap\b|systemctl\b|service\b|git\b|docker\b|"
        r"curl\b|wget\b|ping\b|echo\b|cat\b|head\b|tail\b|grep\b|find\b|ps\b|kill\b|uname\b|uptime\b|whoami\b|df\b|free\b|du\b|tar\b|unzip\b|zip\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(sudo|mkdir|rmdir|rm|mv|cp|touch|chmod|chown|apt|apt-get|pip|pip3|npm|dpkg|systemctl|docker|git)\s+\S+",
        re.IGNORECASE,
    ),
    # Directory / file operations in English, Tanglish, or Tamil
    re.compile(
        r"\b(create|make|new|delete|remove|erase|rename|move|copy|list|show\s+files\s+in)\s+"
        r"(a\s+|the\s+|new\s+)?(folder|directory|dir|file|files)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(folder|fold|directory|dir|file|files|ஃபோல்டர்|போல்டர்|டைரக்டரி|ஃபைல்|பைல்).{0,55}"
        r"(create|make|delete|remove|rename|move|copy|list|check|exist|exists|available|utilization|size|usage|count|"
        r"உருவாக்கு|உருவாக்க|கிரியேட்|டெலீட்|நீக்கு|அழி|மாற்று|பண்ணு|பண்ணுங்க|இருக்கா|இருக்கு|உள்ளதா|செக்|எத்தனை|எவ்ளோ|எவ்வளவு)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(எத்தனை|என்ன|ஏதாச்சு|ஏதாச்சும்|any|how\s+many|what).{0,25}(files|file|folders|folder|items|ஃபைல்ஸ்|ஃபைல்)",
        re.IGNORECASE,
    ),
    # GPU / PCI / USB / network / process / service / system automation commands
    re.compile(
        r"\b(gpu|graphics\s+card|video\s+card|nvidia|lspci|lsusb|lshw|lsblk|ip\s+address|open\s+ports?|listening\s+ports?|"
        r"running\s+processes|top\s+processes|uptime|kernel\s+version|os\s+version|systemctl)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(mkdir|rmdir|rm\s+-|touch\s+\S+|chmod\s+\S+|lspci|lsusb|du\s+-|df\s+-|ss\s+-|ps\s+aux)\b",
        re.IGNORECASE,
    ),
    # Package installation / removal / upgrade in English, Tanglish, or Tamil
    re.compile(
        r"\b(?:install|uninstall|reinstall)\s+(?:the\s+|a\s+)?(?:package|packages|library|module|tool|app|software|[A-Za-z0-9][A-Za-z0-9._+-]{1,32})\b|"
        r"\b(?:upgrade|update|remove)\s+(?:the\s+|a\s+)?(?:package|packages|library|module|tool|app|software|system|apt|pip|npm)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:install|uninstall|apt(?:-get)?|pip3?|npm|இன்ஸ்டால்|அன்இன்ஸ்டால்).{0,25}(?:பண்ணு|பண்ணுங்க|செய்|செய்யுங்க|package|பேக்கேஜ்)|"
        r"(?:package|பேக்கேஜ்|system|சிஸ்டம்).{0,18}(?:அப்டேட்|update|upgrade).{0,14}(?:பண்ணு|பண்ணுங்க|செய்|செய்யுங்க)",
        re.IGNORECASE,
    ),
    # Tamil/Tanglish command execution phrases
    re.compile(
        r"(கமாண்ட்|command|terminal|டெர்மினல்|ஷெல்|shell).{0,30}(run|execute|ஓட்டு|பண்ணு|பண்ணுங்க|இயக்கு|போடு)",
        re.IGNORECASE,
    ),
]

_NON_CMD_INSTALL_EXCLUSIONS = re.compile(
    r"\b(?:what\s+is|explain|how\s+(?:does|to|do\s+i)|meaning\s+of|difference\s+between|tell\s+me\s+about|"
    r"draft|compose|write\s+(?:an?\s+)?(?:email|mail|letter|message|note|essay|story|poem))\b|"
    r"(?:email|mail|மெயில்|இமெயில்|லெட்டர்).{0,24}(?:draft|write|எழுது|எழுதி|எழுத|டிராஃப்ட்)|"
    r"(?:எப்படி\s*(?:இன்ஸ்டால்|பண்ண|செய்ய))",
    re.IGNORECASE,
)

_METRIC_DEFINITION_EXCLUSION_RE = re.compile(
    r"^\s*(?:what\s+is\s+(?:a\s+|an\s+)?(?:cpu|ram|memory|disk|storage|time|date)\s*[?.!]*\s*$|"
    r"(?:explain|how\s+does|meaning\s+of|difference\s+between|tell\s+me\s+about)\b)",
    re.IGNORECASE,
)

_METRIC_PATTERNS: Dict[str, List[re.Pattern[str]]] = {
    "date": [
        re.compile(
            r"\b(today'?s?\s+date|current\s+date|what(?:'s|\s+is)\s+(?:the\s+)?date|what\s+day\s+is\s+(?:it|today)|tell\s+(?:me\s+)?(?:the\s+)?date)\b",
            re.IGNORECASE,
        ),
        re.compile(r"(இன்னைக்கு|இன்னிக்கு|இன்னக்கி|இன்றைய|இன்று|தற்போதைய|இப்ப|இப்போ|இப்போது).{0,18}(தேதி|கிழமை|நாள்|\bdate\b|\bday\b)", re.IGNORECASE),
        re.compile(
            r"(தேதி|கிழமை|\bdate\b).{0,12}(என்ன|ன்னு|எத்தனை|எத்தன|சொல்லு|சொல்லுங்க|சொல்ல\s*முடியுமா)|(என்ன|எத்தனை)\s*(தேதி|கிழமை|\bdate\b)",
            re.IGNORECASE,
        ),
    ],
    "time": [
        re.compile(
            r"\b(current\s+time|what(?:'s|\s+is)\s+(?:the\s+)?time|what\s+time\s+is\s+it|time\s+now|tell\s+(?:me\s+)?(?:the\s+)?time|time\s+please)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"(இப்ப|இப்போ|இப்போது|தற்போது|கரண்ட்).{0,16}(நேரம்|மணி|டைம்|\btime\b)",
            re.IGNORECASE,
        ),
        re.compile(
            r"(மணி|நேரம்|டைம்|\btime\b).{0,14}(என்ன|எத்தனை|எத்தனைய|எத்தன|ஆச்சு|ஆகுது|சொல்லு|சொல்லுங்க|சொல்ல\s*முடியுமா)|"
            r"(என்ன|எத்தனை|எத்தனைய|எத்தன)\s*(மணி|நேரம்|டைம்|\btime\b)",
            re.IGNORECASE,
        ),
    ],
    "cpu": [
        re.compile(
            r"\b(cpu(?:\s+usage|\s+utili[sz]\w*|\s+load|\s+stats?|\s+metrics?|\s+percent(?:age)?|\s+cores?|\s+status)?|"
            r"cp\s+(?:usage|utili[sz]\w*|load|percent(?:age)?|status)|load\s+average)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bprocessor\b.{0,18}(usage|utili[sz]\w*|load|percent|எவ்ளோ|எவ்வளவு|இருக்கு|சொல்லு)",
            re.IGNORECASE,
        ),
        re.compile(r"(சிபியு|சிபிஇயு|சி\.பி\.யு|சிபி\s*யூட்டிலைசேஷன்)", re.IGNORECASE),
    ],
    "ram": [
        re.compile(
            r"\b(ram(?:\s+usage|\s+utili[sz]\w*|\s+free|\s+available|\s+stats?|\s+metrics?|\s+status)?|"
            r"memory\s+(?:usage|utili[sz]\w*|free|available|stats?|metrics?|status|left)|free\s+(?:ram|memory))\b",
            re.IGNORECASE,
        ),
        re.compile(r"(ராம்|மெமரி|\bram\b|\bmemory\b).{0,22}(எவ்வளவு|எவ்ளோ|usage|utili[sz]\w*|free|ஃப்ரீ|இருக்கு|சொல்லு|check|செக்|status|ஸ்டேட்டஸ்)", re.IGNORECASE),
    ],
    "disk": [
        re.compile(
            r"\b(disk(?:\s+space|\s+usage|\s+utili[sz]\w*|\s+free|\s+available|\s+stats?|\s+metrics?|\s+status)?|"
            r"storage(?:\s+space|\s+usage|\s+utili[sz]\w*|\s+free|\s+left)?|hard\s*disk|free\s+space)\b",
            re.IGNORECASE,
        ),
        re.compile(r"(டிஸ்க்|ஸ்டோரேஜ்).{0,22}(ஸ்பேஸ்|space|எவ்வளவு|எவ்ளோ|usage|utili[sz]\w*|free|ஃப்ரீ|இருக்கு|சொல்லு|check|செக்|status|ஸ்டேட்டஸ்)?", re.IGNORECASE),
    ],
    "resources": [
        re.compile(
            r"\bsystem\b.{0,18}(utili[sz]\w*|usage|resources?|load)",
            re.IGNORECASE,
        ),
        re.compile(r"(சிஸ்டம்|சர்வர்).{0,18}(யூட்டிலைசேஷன்|யூசேஜ்|utili[sz]\w*|usage)", re.IGNORECASE),
    ],
    "all": [
        re.compile(r"\b(system\s+(?:metrics?|status|stats?|info|health)|server\s+(?:metrics?|status|stats?|health)|pc\s+status|machine\s+status)\b", re.IGNORECASE),
        re.compile(r"(சிஸ்டம்|சர்வர்).{0,18}(ஸ்டேட்டஸ்|மெட்ரிக்ஸ்|தகவல்|நிலை|status|metrics|info|health)", re.IGNORECASE),
    ],
}

_DATE_TIME_COMBO_RE = re.compile(
    r"\b(date\s*(?:and|&)\s*time|time\s*(?:and|&)\s*date|datetime)\b|(தேதி.{0,10}நேரம்|நேரம்.{0,10}தேதி)",
    re.IGNORECASE,
)


def detect_command_execution_intent(user_text: str) -> bool:
    """Return True if the user is requesting a shell command, directory op, or package install."""
    txt = (user_text or "").strip()
    if not txt:
        return False
    if _NON_CMD_INSTALL_EXCLUSIONS.search(txt):
        # Explanatory questions ("What is pip install?", "Explain mkdir") are general chat,
        # unless the user explicitly says "run ..." or "execute ...".
        if not re.search(r"\b(run|execute)\b", txt, re.IGNORECASE):
            return False
    for pat in _COMMAND_EXECUTION_PATTERNS:
        if pat.search(txt):
            return True
    return False


_META_COMPLAINT_RE = re.compile(
    r"(கேட்டா|கேட்டேன்|கேட்ட\s+\w+\s+மட்டும்|மட்டும்\s+இல்லாம|எதுக்கு\s+full|why\s+did\s+you|i\s+only\s+asked|you\s+gave\s+me\s+all)",
    re.IGNORECASE,
)


def detect_readonly_metric_request(user_text: str) -> Optional[Tuple[List[str], str]]:
    """Detect autonomous read-only system metric queries (date, time, CPU, RAM, disk).

    Returns `(requested_metrics, disk_path)` or `None`.
    NEVER triggers if the utterance is actually requesting command execution / installation,
    asking a definitional question, or complaining about a prior response.
    """
    txt = (user_text or "").strip()
    if not txt:
        return None
    if detect_command_execution_intent(txt):
        return None
    if _METRIC_DEFINITION_EXCLUSION_RE.search(txt):
        return None
    if _META_COMPLAINT_RE.search(txt):
        return None

    requested: List[str] = []
    if _DATE_TIME_COMBO_RE.search(txt):
        requested.extend(["date", "time"])

    for key in ("date", "time", "cpu", "ram", "disk"):
        for pat in _METRIC_PATTERNS[key]:
            if pat.search(txt):
                if key not in requested:
                    requested.append(key)
                break

    if not requested:
        for pat in _METRIC_PATTERNS["resources"]:
            if pat.search(txt):
                requested = ["cpu", "ram", "disk"]
                break

    if not requested:
        for pat in _METRIC_PATTERNS["all"]:
            if pat.search(txt):
                requested = list(VALID_METRIC_KEYS)
                break

    if not requested:
        return None

    # Optional explicit path for disk queries (e.g., "disk space on /home")
    disk_path = "/"
    if "disk" in requested:
        m_path = re.search(r"(?:on|in|for|of)\s+(/[A-Za-z0-9_./-]+)", txt)
        if m_path:
            disk_path = m_path.group(1)

    return requested, disk_path


# ---------------------------------------------------------------------------
# Mode 2: Human-in-the-Loop Command Classification, Consent & Execution
# ---------------------------------------------------------------------------

def infer_command_category(command: str) -> CommandCategory:
    """Classify a formulated command as package_installation, directory_operation, or system_command."""
    cmd = (command or "").strip()
    first_tokens = re.sub(r"^sudo\s+", "", cmd, flags=re.IGNORECASE).strip().lower()
    if re.match(
        r"^(apt|apt-get|pip|pip3|npm|yarn|pnpm|dpkg|snap|brew|conda|uv|apk|yum|dnf|pacman)\b",
        first_tokens,
    ) or re.search(r"\b(pip3?\s+install|apt(?:-get)?\s+(?:install|remove|purge|upgrade|update)|npm\s+(?:i|install|uninstall))\b", cmd, re.IGNORECASE):
        return "package_installation"
    if re.match(
        r"^(mkdir|rmdir|rm|mv|cp|touch|ls|tree|chmod|chown|ln|find)\b",
        first_tokens,
    ):
        return "directory_operation"
    return "system_command"


def sanitize_proposed_command(raw_command: str) -> str:
    """Clean markdown fences / leading shell prompts from a formulated command string."""
    cmd = (raw_command or "").strip()
    if cmd.startswith("```"):
        lines = [ln for ln in cmd.splitlines() if not ln.strip().startswith("```")]
        cmd = "\n".join(lines).strip()
    cmd = cmd.strip("`").strip()
    if cmd.startswith("$ "):
        cmd = cmd[2:].strip()
    # Keep single line if multiple lines accidentally include prose
    lines = [ln.strip() for ln in cmd.splitlines() if ln.strip()]
    return lines[0] if lines else ""


def _extract_spoken_home_user(txt: str) -> Optional[str]:
    """Extract Linux username from Tamil/Tanglish/English phrases like 'superங்கிற user-உடைய home directory'."""
    m = re.search(
        r"\b([A-Za-z0-9_.-]+?)(?:ங்கிற|அப்படிங்கிற|-ஓடைய|-ஓட|-உடைய|\s+அப்படிங்கிற|\s+என்ற)?\s*(?:user(?:[- ]?(?:ஓட|ஓடைய|உடைய|in|of))?\s*)?home\s+directory",
        txt,
        re.IGNORECASE,
    )
    if m:
        u = m.group(1).strip()
        if u.lower() not in ("my", "the", "a", "user", "in", "on", "of", "current", "this", "that", "sorry"):
            return u
    return None


def _extract_spoken_folder_name(txt: str) -> Optional[str]:
    """Extract a spoken folder/file name from Tamil/Tanglish/English phrases."""
    # 1. Explicit English: "folder called/named X"
    m = re.search(
        r"(?:folder|fold|directory|dir|file)\s+(?:called|named)\s+([A-Za-z0-9_./-]+)",
        txt,
        re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()
    # 2. Tamil quotative: "hello அப்படின்னு சொல்லி ஒரு folder", "jar அப்படிங்கிற ஒரு fold-ல", "jar-உன்னு சொல்லி ஒரு folder"
    m = re.search(
        r"\b([A-Za-z0-9_.-]+)(?:-உன்னு|-ன்னு|-னு|\s+அப்படின்னு|\s+அப்படிங்கிற|\s+என்ற|\s+என்கிற|\s+ன்னு|\s+னு)\s+"
        r"(?:சொல்லி\s+)?(?:ஒரு\s+)?(?:file\s+create\s+sorry\s+)?(?:folder|fold|directory|dir|file|ஃபோல்டர்|போல்டர்|டைரக்டரி)",
        txt,
        re.IGNORECASE,
    )
    if m:
        cand = m.group(1).strip()
        if cand.lower() not in ("a", "the", "new", "one", "oru", "my", "this", "that", "super", "user"):
            return cand
    # 3. Direct "<name> folder/fold" (e.g. "demo folder create", "jar fold-ல")
    m = re.search(
        r"\b([A-Za-z0-9_.-]+)\s+(?:folder|fold|directory|ஃபோல்டர்|டைரக்டரி)(?:[- ]?(?:ல|அ|ஐ|கு|க்கு|உள்ள|இல்))?",
        txt,
        re.IGNORECASE,
    )
    if m:
        cand = m.group(1).strip()
        if cand.lower() not in (
            "a", "an", "the", "new", "my", "this", "that", "home", "current", "create",
            "make", "delete", "remove", "list", "check", "recent", "last", "same", "inside", "in", "on", "of",
        ):
            return cand
    # 4. Explicit absolute path
    m_abs = re.search(r"(/[A-Za-z0-9_./-]+)", txt)
    if m_abs:
        return m_abs.group(1).strip()
    return None


def _refers_to_recent_or_last_folder(txt: str) -> bool:
    """Detect contextual references like 'recent-ஆ create பண்ண folder', 'அந்த folder', 'that folder', 'inside it'."""
    return bool(
        re.search(
            r"(recent-?ஆ\s+create|just\s+created|last\s+created|இப்ப\s+create\s+பண்ண|முன்னாடி\s+create\s+பண்ண|"
            r"அந்த\s+(?:folder|fold|directory|ஃபோல்டர்|டைரக்டரி)|that\s+(?:folder|directory)|inside\s+it|in\s+that\s+folder)",
            txt,
            re.IGNORECASE,
        )
    )


def formulate_command_heuristically(
    user_text: str,
    *,
    ctx: Optional[SessionAutomationContext] = None,
) -> Optional[Tuple[str, str, CommandCategory]]:
    """Deterministic fast command formulator for voice-driven Linux automation (0 ms latency).

    Uses session context (`ctx.home_dir`, `ctx.cwd`, `ctx.last_path`) to resolve relative
    folders, contextual references ('recent-ஆ create பண்ண folder'), and STT slips.
    Returns `(command, action_summary, category)` or `None` when LLM formulation is better.
    """
    txt = (user_text or "").strip()
    if not txt:
        return None

    home_dir = ctx.home_dir if ctx else str(Path.home())
    home_user = _extract_spoken_home_user(txt)
    base_dir = f"/home/{home_user}" if home_user else home_dir

    # 1. Explicit backticked command: e.g. "run `ls -la /tmp`"
    m_bt = re.search(r"`([^`]+)`", txt)
    if m_bt:
        cmd = sanitize_proposed_command(m_bt.group(1))
        if cmd:
            cat = infer_command_category(cmd)
            return cmd, f"Run `{cmd}`", cat

    # 2. Direct shell prefix: "mkdir -p /tmp/demo", "pip install requests", "sudo apt install htop"
    m_direct = re.match(
        r"^\s*((?:sudo\s+)?(?:mkdir|rmdir|rm|mv|cp|touch|chmod|chown|ls|apt|apt-get|pip|pip3|npm|dpkg|systemctl|docker|git|uname|uptime|whoami|df|free|du|echo|cat|ping|curl|ss|ps|ip|lsusb|lspci)\b.*)$",
        txt,
        re.IGNORECASE,
    )
    if m_direct:
        cmd = sanitize_proposed_command(m_direct.group(1))
        if cmd:
            cat = infer_command_category(cmd)
            return cmd, f"Execute `{cmd}`", cat

    # 3. "run/execute <cmd>"
    m_run = re.match(
        r"^\s*(?:please\s+)?(?:run|execute)\s+(?:the\s+|this\s+)?(?:command\s+)?(.+?)(?:\s+command)?\s*$",
        txt,
        re.IGNORECASE,
    )
    if m_run:
        candidate = sanitize_proposed_command(m_run.group(1))
        if candidate and re.match(
            r"^(?:sudo\s+)?(?:ls|mkdir|rmdir|rm|mv|cp|touch|chmod|chown|apt|apt-get|pip|pip3|npm|dpkg|systemctl|service|git|docker|curl|wget|ping|echo|cat|head|tail|grep|find|ps|kill|uname|uptime|whoami|df|free|du|pwd|date|id|hostname|ss|ip|lsusb|lspci)\b",
            candidate,
            re.IGNORECASE,
        ):
            cat = infer_command_category(candidate)
            return candidate, f"Execute command `{candidate}`", cat

    # 4. Create folder/directory (English AND Tamil/Tanglish: "super home directory-ல hello folder create பண்ணு")
    m_mkdir_en = re.search(
        r"\b(?:create|make)\s+(?:a\s+|new\s+)?(?:folder|directory|dir)\s+(?:called\s+|named\s+)?([A-Za-z0-9_./-]+)(?:\s+(?:in|inside|at|under)\s+([A-Za-z0-9_./~-]+))?",
        txt,
        re.IGNORECASE,
    )
    if m_mkdir_en:
        name = m_mkdir_en.group(1).strip()
        parent = (m_mkdir_en.group(2) or "").strip()
        target = f"{parent.rstrip('/')}/{name.lstrip('/')}" if parent and not name.startswith("/") else name
        cmd = f"mkdir -p {target}"
        return cmd, f"Create directory {target}", "directory_operation"

    if (
        re.search(r"(folder|fold|directory|dir|ஃபோல்டர்|போல்டர்|டைரக்டரி)", txt, re.IGNORECASE)
        and re.search(r"(create\s+பண்ண|உருவாக்கு|உருவாக்க|கிரியேட்\s+பண்ண)", txt, re.IGNORECASE)
        and not re.search(r"(இருக்கா|உள்ளதா|available|exist|files?\s+இருக்கா|recent-?ஆ\s+create)", txt, re.IGNORECASE)
    ):
        fname = _extract_spoken_folder_name(txt)
        if fname:
            target = _resolve_folder_name_in_dir(fname, base_dir, ctx=ctx, must_exist_fuzzy=False)
            return f"mkdir -p {target}", f"Create directory {target}", "directory_operation"

    # 5. Delete folder/file: "delete folder /tmp/demo" or "recent-ஆ create பண்ண folder delete பண்ணு"
    m_rm_en = re.search(
        r"\b(?:delete|remove)\s+(?:the\s+)?(folder|directory|dir|file)\s+(?:called\s+|named\s+)?([A-Za-z0-9_./~-]+)",
        txt,
        re.IGNORECASE,
    )
    if m_rm_en:
        kind = m_rm_en.group(1).lower()
        target = m_rm_en.group(2).strip()
        cmd = f"rm -rf {target}" if kind in ("folder", "directory", "dir") else f"rm -f {target}"
        return cmd, f"Delete {kind} {target}", "directory_operation"

    if re.search(r"(delete|remove|டெலீட்|அழி|நீக்கு)", txt, re.IGNORECASE) and re.search(
        r"(folder|fold|directory|file|ஃபோல்டர்|டைரக்டரி)", txt, re.IGNORECASE
    ):
        if _refers_to_recent_or_last_folder(txt) and ctx and ctx.last_path:
            return f"rm -rf {ctx.last_path}", f"Delete directory {ctx.last_path}", "directory_operation"
        fname = _extract_spoken_folder_name(txt)
        if fname:
            target = _resolve_folder_name_in_dir(fname, base_dir, ctx=ctx, must_exist_fuzzy=True)
            is_file = bool(re.search(r"\bfile\b|ஃபைல்", txt, re.IGNORECASE)) and not re.search(r"folder|directory", txt, re.IGNORECASE)
            cmd = f"rm -f {target}" if is_file else f"rm -rf {target}"
            return cmd, f"Delete {target}", "directory_operation"

    # 6. List / count / check files INSIDE a directory (English, Tamil, Tanglish + contextual `last_path`)
    m_ls = re.search(
        r"\b(?:list|show)\s+(?:all\s+)?(?:files|contents|directory)\s+(?:in|of|under)\s+([A-Za-z0-9_./~-]+)",
        txt,
        re.IGNORECASE,
    )
    if m_ls:
        target = m_ls.group(1).strip()
        return f"ls -la {target}", f"List files in {target}", "directory_operation"

    is_files_inside_q = bool(
        re.search(
            r"(எத்தனை\s+files|files?\s+(?:இருக்கா|இருக்கு|உள்ளதா)|ஏதாச்சு\w*\s+files?|what\s+files|how\s+many\s+files|any\s+files|"
            r"உள்ள\s+என்ன\s+இருக்கு|contents)",
            txt,
            re.IGNORECASE,
        )
    )
    if is_files_inside_q:
        # Priority 1: Contextual reference ("recent-ஆ create பண்ண aloneற folder-ல ஏதாச்சும் files இருக்கா?")
        if _refers_to_recent_or_last_folder(txt) and ctx and ctx.last_path:
            return f"ls -la {ctx.last_path}", f"List files in {ctx.last_path}", "directory_operation"
        # Priority 2: Specific named subfolder ("jar அப்படிங்கிற fold-ல ஏதாச்சு files இருக்கா?")
        fname = _extract_spoken_folder_name(txt)
        if fname:
            target = _resolve_folder_name_in_dir(fname, base_dir, ctx=ctx, must_exist_fuzzy=True)
            return f"ls -la {target}", f"List files in {target}", "directory_operation"
        # Priority 3: Home directory itself ("superங்கிற user-உடைய home directory-ல எத்தனை files இருக்கு?")
        if re.search(r"home\s+directory|ஹோம்\s+டைரக்டரி", txt, re.IGNORECASE):
            return f"ls -la {base_dir}", f"List files in {base_dir}", "directory_operation"
        if ctx and ctx.last_path:
            return f"ls -la {ctx.last_path}", f"List files in {ctx.last_path}", "directory_operation"

    # 6b. Check if a folder/file exists in a home or named directory (Tamil/Tanglish/English)
    if re.search(
        r"(இருக்கா|உள்ளதா|available|exist|exists|check\s+(?:if|whether))",
        txt,
        re.IGNORECASE,
    ) and re.search(r"(folder|fold|directory|dir|file|ஃபோல்டர்|போல்டர்|டைரக்டரி|ஃபைல்)", txt, re.IGNORECASE):
        if _refers_to_recent_or_last_folder(txt) and ctx and ctx.last_path:
            return f"ls -la {ctx.last_path}", f"Check contents of {ctx.last_path}", "directory_operation"
        target_name = _extract_spoken_folder_name(txt)
        if target_name:
            full_target = _resolve_folder_name_in_dir(target_name, base_dir, ctx=ctx, must_exist_fuzzy=True)
            return f"ls -ld {full_target}", f"Check if {full_target} exists", "directory_operation"

    # 6c. Directory utilization / disk usage for a specific directory (e.g. "/tmp", "/dev", "டெப்", "டெம்ப்")
    if re.search(r"(directory|folder|fold|டைரக்டரி|ஃபோல்டர்)", txt, re.IGNORECASE) and re.search(
        r"(utili[sz]\w*|usage|size|space|எவ்வளவு|எவ்ளோ)",
        txt,
        re.IGNORECASE,
    ):
        dir_target = None
        m_abs_dir = re.search(r"(/[A-Za-z0-9_./-]+)", txt)
        if m_abs_dir:
            dir_target = m_abs_dir.group(1).strip()
        elif re.search(r"(\btmp\b|\btemp\b|டெம்ப்)", txt, re.IGNORECASE):
            dir_target = "/tmp"
        elif re.search(r"(\bdev\b|டெப்|டெவ்)", txt, re.IGNORECASE):
            dir_target = "/dev"
        elif re.search(r"(\bhome\b|ஹோம்)", txt, re.IGNORECASE):
            dir_target = base_dir
        elif re.search(r"(\bvar\b|வார்)", txt, re.IGNORECASE):
            dir_target = "/var"
        elif _refers_to_recent_or_last_folder(txt) and ctx and ctx.last_path:
            return f"du -sh {ctx.last_path}", f"Check size of {ctx.last_path}", "directory_operation"
        if dir_target:
            return f"df -h {dir_target}", f"Check disk utilization of {dir_target}", "directory_operation"

    # 6d. GPU / Graphics card / PCI / USB / Network / Processes / Services / System info
    if re.search(r"\b(gpu|graphics\s+card|video\s+card|nvidia|lspci)\b", txt, re.IGNORECASE):
        return (
            "lspci -nnk | grep -iE 'vga|3d|display'",
            "Check connected GPU and graphics card details",
            "system_command",
        )
    if re.search(r"\b(lsusb|usb\s+devices?)\b", txt, re.IGNORECASE):
        return "lsusb", "List connected USB devices", "system_command"
    if re.search(r"\b(ip\s+address|network\s+interfaces?|my\s+ip)\b", txt, re.IGNORECASE):
        return "ip -br addr", "Show network interfaces and IP addresses", "system_command"
    if re.search(r"\b(open\s+ports?|listening\s+ports?)\b", txt, re.IGNORECASE):
        return "ss -tulnp", "List open listening network ports", "system_command"
    if re.search(r"\b(running\s+processes|top\s+processes)\b", txt, re.IGNORECASE):
        return "ps aux --sort=-%cpu | head -n 15", "List top CPU-consuming processes", "system_command"
    if re.search(r"\buptime\b", txt, re.IGNORECASE):
        return "uptime -p", "Check system uptime", "system_command"
    if re.search(r"\b(kernel\s+version|os\s+version)\b", txt, re.IGNORECASE):
        return "uname -a", "Show Linux kernel and OS version", "system_command"
    m_svc = re.search(
        r"\b(status|start|stop|restart)\s+(?:the\s+)?([A-Za-z0-9_@.-]+)\s+service\b|"
        r"\bservice\s+([A-Za-z0-9_@.-]+)\s+(status|start|stop|restart)\b",
        txt,
        re.IGNORECASE,
    )
    if m_svc:
        action = (m_svc.group(1) or m_svc.group(4) or "status").lower()
        svc = (m_svc.group(2) or m_svc.group(3) or "").strip()
        if svc:
            prefix = "" if action == "status" else "sudo "
            return f"{prefix}systemctl {action} {svc}", f"{action.title()} {svc} service", "system_command"

    # 7. Package install: "install htop", "install python package requests", "htop package install பண்ணு"
    m_pip = re.search(
        r"\b(?:pip3?|python)\s+(?:package\s+)?install\s+([A-Za-z0-9_.-]+)|\binstall\s+(?:the\s+)?python\s+(?:package|library|module)\s+([A-Za-z0-9_.-]+)",
        txt,
        re.IGNORECASE,
    )
    if m_pip:
        pkg = (m_pip.group(1) or m_pip.group(2) or "").strip()
        if pkg:
            cmd = f"pip install {pkg}"
            return cmd, f"Install Python package {pkg}", "package_installation"

    m_npm = re.search(
        r"\bnpm\s+install\s+([@A-Za-z0-9_./-]+)|\binstall\s+(?:the\s+)?(?:npm|node)\s+(?:package|module)\s+([@A-Za-z0-9_./-]+)",
        txt,
        re.IGNORECASE,
    )
    if m_npm:
        pkg = (m_npm.group(1) or m_npm.group(2) or "").strip()
        if pkg:
            cmd = f"npm install {pkg}"
            return cmd, f"Install npm package {pkg}", "package_installation"

    m_apt = re.search(
        r"\binstall\s+(?:the\s+)?(?:package\s+)?([A-Za-z0-9][A-Za-z0-9+_.-]*)(?:\s+package)?\b",
        txt,
        re.IGNORECASE,
    )
    if m_apt:
        pkg = m_apt.group(1).strip()
        if pkg.lower() not in ("a", "the", "this", "that", "it", "package", "packages", "some", "my"):
            cmd = f"sudo apt-get install -y {pkg}"
            return cmd, f"Install system package {pkg}", "package_installation"

    m_apt_ta = re.search(
        r"([A-Za-z0-9][A-Za-z0-9+_.-]*)\s+(?:package\s+|பேக்கேஜ்\s+)?(?:install|இன்ஸ்டால்)\s*(?:பண்ணு|பண்ணுங்க|செய்|செய்யுங்க)?",
        txt,
        re.IGNORECASE,
    )
    if m_apt_ta:
        pkg = m_apt_ta.group(1).strip()
        if pkg.lower() not in ("please", "can", "you", "package"):
            cmd = f"sudo apt-get install -y {pkg}"
            return cmd, f"Install system package {pkg}", "package_installation"

    return None


# ---------------------------------------------------------------------------
# Strict Read-Only vs. Write/Mutating Shell Command Classifier
# ---------------------------------------------------------------------------

_PURE_READONLY_BINARIES = frozenset(
    {
        "ls", "dir", "vdir", "stat", "file", "pwd", "du", "df", "lsblk", "blkid", "tree",
        "cat", "head", "tail", "wc", "grep", "egrep", "fgrep", "rg", "cut", "tr", "uniq",
        "nl", "tac", "rev", "strings", "md5sum", "sha1sum", "sha256sum", "sha512sum",
        "readlink", "realpath", "basename", "dirname", "which", "whereis",
        "uname", "hostname", "uptime", "whoami", "id", "groups", "who", "w", "last",
        "date", "cal", "lsb_release", "lscpu", "lsmem", "free", "lspci", "lsusb", "lshw",
        "lsmod", "ps", "pgrep", "nproc", "arch", "printenv", "ss", "netstat", "arp",
        "getent", "locale", "echo", "printf", "sensors", "acpi", "inxi", "neofetch",
        "fastfetch", "vmstat", "iostat", "mpstat", "sar", "apt-cache", "true", "false",
    }
)

_UNSAFE_SHELL_METACHAR_RE = re.compile(r"(?:[><;`\n\r\x00]|&&|\|\||\$\(|&)")


def _split_shell_pipeline(command: str) -> Optional[List[str]]:
    """Split a shell command on unquoted single `|` pipes; return None on unbalanced quotes."""
    segments: List[str] = []
    cur: List[str] = []
    in_single = False
    in_double = False
    escaped = False
    i = 0
    n = len(command)
    while i < n:
        ch = command[i]
        if escaped:
            cur.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            cur.append(ch)
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            cur.append(ch)
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            cur.append(ch)
            i += 1
            continue
        if ch == "|" and not in_single and not in_double:
            seg = "".join(cur).strip()
            if not seg:
                return None
            segments.append(seg)
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    if in_single or in_double or escaped:
        return None
    tail = "".join(cur).strip()
    if not tail:
        return None
    segments.append(tail)
    return segments


def _is_readonly_pipeline_segment(segment: str) -> bool:
    """Validate a single pipeline segment against the strict read-only command allowlist."""
    try:
        tokens = shlex.split(segment)
    except ValueError:
        return False
    if not tokens:
        return False

    # Reject inline env-var assignments (e.g. FOO=bar cmd) or shell builtins/elevators
    if "=" in tokens[0] and not tokens[0].startswith("/"):
        return False

    binary = os.path.basename(tokens[0]).lower()
    args = tokens[1:]
    args_low = [a.lower() for a in args]

    if binary in _PURE_READONLY_BINARIES:
        return True

    if binary == "sort":
        return not any(a == "-o" or a.startswith("-o") or a == "--output" or a.startswith("--output=") for a in args_low)

    if binary == "find":
        forbidden_find = {"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprintf", "-fls"}
        return not any(a in forbidden_find for a in args_low)

    if binary == "dmesg":
        return not any(a in ("-c", "-C", "--clear", "--read-clear") for a in args)

    if binary == "top":
        return any(a == "-b" or a.startswith("-b") for a in args_low) and any(
            a == "-n" or a.startswith("-n") for a in args_low
        )

    if binary == "nvidia-smi":
        mutating = {"-pm", "--persistence-mode", "-pl", "--power-limit", "-c", "--compute-mode", "-r", "--gpu-reset", "-ac", "-lgc", "-rgc"}
        return not any(a in mutating or any(a.startswith(m + "=") for m in mutating) for a in args_low)

    if binary in ("hostnamectl", "timedatectl"):
        non_flag = [a for a in args_low if not a.startswith("-")]
        return not non_flag or non_flag[0] in ("status", "show", "timesync-status")

    if binary == "ip":
        non_flag = [a for a in args_low if not a.startswith("-")]
        if not non_flag:
            return True
        readonly_obj = {"addr", "address", "a", "route", "r", "link", "l", "neigh", "n", "rule"}
        mutating_ip = {"add", "del", "delete", "set", "change", "replace", "flush", "append", "up", "down"}
        return non_flag[0] in readonly_obj and not any(tok in mutating_ip for tok in non_flag[1:])

    if binary == "systemctl":
        non_flag = [a for a in args_low if not a.startswith("-")]
        if not non_flag:
            return False
        return non_flag[0] in (
            "status", "is-active", "is-enabled", "is-failed",
            "list-units", "list-unit-files", "list-timers", "list-sockets", "show",
        )

    if binary == "journalctl":
        return not any(
            a in ("--rotate", "--flush", "--relinquish-var", "--sync")
            or a.startswith("--vacuum-")
            for a in args_low
        )

    if binary in ("dpkg", "dpkg-query"):
        readonly_flags = {"-l", "--list", "-s", "--status", "-L", "--listfiles", "-S", "--search", "-W", "--show", "--print-architecture"}
        return bool(args) and any(a in readonly_flags for a in args) and not any(
            a in ("-i", "--install", "-r", "--remove", "-P", "--purge", "--unpack", "--configure")
            for a in args
        )

    if binary == "apt":
        non_flag = [a for a in args_low if not a.startswith("-")]
        return bool(non_flag) and non_flag[0] in ("list", "search", "show", "policy")

    if binary in ("pip", "pip3"):
        non_flag = [a for a in args_low if not a.startswith("-")]
        if any(a in ("--version", "-V") for a in args):
            return True
        return bool(non_flag) and non_flag[0] in ("list", "show", "freeze", "check")

    if binary == "git":
        # Allow optional `-C <dir>` before subcommand
        idx = 0
        while idx < len(args_low):
            if args_low[idx] == "-c" or args_low[idx] == "-C":
                idx += 2
            elif args_low[idx].startswith("-"):
                idx += 1
            else:
                break
        if idx >= len(args_low):
            return False
        sub = args_low[idx]
        rest = args_low[idx + 1 :]
        if sub in ("status", "log", "diff", "show", "rev-parse", "describe", "ls-files"):
            return True
        if sub == "branch":
            return not any(a in ("-d", "-D", "-m", "-M", "-c", "-C", "--delete", "--move", "--copy") for a in rest) and not any(
                not a.startswith("-") for a in rest
            )
        if sub == "remote":
            return not rest or rest == ["-v"] or rest == ["--verbose"]
        return False

    if binary == "docker":
        non_flag = [a for a in args_low if not a.startswith("-")]
        if not non_flag:
            return False
        if non_flag[0] in ("ps", "images", "info", "version", "logs", "inspect", "stats", "top", "port"):
            return True
        if non_flag[0] in ("network", "volume", "image", "container") and len(non_flag) >= 2 and non_flag[1] in ("ls", "list", "inspect"):
            return True
        return False

    return False


def is_readonly_shell_command(command: str) -> bool:
    """Return True ONLY if `command` is provably read-only with zero write/mutation/shell-injection risk.

    Deny-by-default: any redirection (`>`, `>>`, `<`), command chaining (`&&`, `||`, `;`),
    subshell (`$(...)`, backticks), background `&`, `sudo`, file/dir write (`mkdir`, `rm`,
    `mv`, `cp`, `touch`, `chmod`, `chown`), or package/service mutation returns `False` so it
    MUST go through Human-in-the-Loop user approval.
    """
    clean = sanitize_proposed_command(command)
    if not clean:
        return False
    if _UNSAFE_SHELL_METACHAR_RE.search(clean):
        return False
    segments = _split_shell_pipeline(clean)
    if not segments:
        return False
    return all(_is_readonly_pipeline_segment(seg) for seg in segments)


_REJECT_PATTERNS = [
    re.compile(
        r"\b(no|nope|nah|cancel|reject|deny|denied|stop|abort|never|don'?t|do\s+not|skip|discard|decline)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(வேண்டாம்|வேணாம்|வேண்டா|இல்லை|இல்ல|கேன்சல்|நிறுத்து|நிறுத்துங்க|வேணாங்க|வேண்டாங்க|பண்ண\s*வேண்டாம்|run\s*பண்ண\s*வேண்டாம்|execute\s*பண்ண\s*வேண்டாம்)",
        re.IGNORECASE,
    ),
]

_REPEAT_PATTERNS = [
    re.compile(r"\b(repeat|what\s+command|which\s+command|say\s+again|show\s+command)\b", re.IGNORECASE),
    re.compile(r"(என்ன\s*கமாண்ட்|என்ன\s*command|திரும்ப\s*சொல்லு|மறுபடியும்\s*சொல்லு)", re.IGNORECASE),
]

_APPROVE_PATTERNS = [
    re.compile(
        r"^\s*(?:yes|yeah|yep|yup|ok|okay|sure|approve|approved|confirm|confirmed|proceed|go\s+ahead|"
        r"run|run\s+it|execute|execute\s+it|do\s+it|yes\s+please|ok\s+run|ok\s+proceed|yes\s+run|"
        r"yes\s+approve|yes\s+execute|yes\s+do\s+it|allow|granted|continue)\s*[.!?]*\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(approve|approved|confirm|confirmed|proceed|go\s+ahead|run\s+it|execute\s+it|do\s+it|"
        r"yes\s+(?:run|execute|install|create|delete|proceed|approve))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:ஆ|ஆங்க|ஆமா|ஆமாம்|ஆமாங்க|எஸ்|யெஸ்|எஸ்ங்க|யெஸ்ங்க|சரி|சரிங்க|ஓகே|ஓகேங்க|"
        r"அப்ரூவ்|அப்ரூல்|அப்ரூவல்|அப்ரூடு|கன்பார்ம்|கன்ஃபார்ம்|எக்ஸிக்யூட்|"
        r"பண்ணு|பண்ணுங்க|பண்ணலாம்|பண்ணிடு|பண்ணிடுங்க|ஓட்டு|இயக்கு)\s*[.!?]*\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:(?<![\u0B80-\u0BFF])(?:ஆ|ஆமா|ஆமாம்|ஆமாங்க|ஆஹ்|எஸ்|யெஸ்|எஸ்ங்க|யெஸ்ங்க|சரி|சரிங்க|ஓகே|ஓகேங்க)|"
        r"\b(?:ok|okay|yes|yeah|sure)\b).{0,24}"
        r"(?:பண்ண|பண்ணு|பண்ணுங்க|பண்ணலாம்|பண்ணிடு|பண்ணிடுங்க|பண்ணிட்டேன்|கொடுத்துட்டேன்|குடுத்துட்டேன்|"
        r"run|execute|approve|approved|confirm|install|create|delete|போடு|எக்ஸிக்யூட்|அப்ரூவ்|அப்ரூல்)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:run|execute|approve|approved|confirm|install|create|delete|பண்ணு|எக்ஸிக்யூட்|அப்ரூவ்|அப்ரூல்|அப்ரூவல்)\s*"
        r"(?:பண்ண|பண்ணு|பண்ணுங்க|பண்ணலாம்|பண்ணிடு|பண்ணிடுங்க|பண்ணிட்டேன்|கொடுத்துட்டேன்|குடுத்துட்டேன்|கொடுத்திட்டேன்|குடுத்திட்டேன்)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<![\u0B80-\u0BFF])(?:அப்ரூவ்|அப்ரூல்|அப்ரூவல்|அப்ரூடு|கன்பார்ம்|கன்ஃபார்ம்)(?![\u0B80-\u0BFF])",
        re.IGNORECASE,
    ),
]


def classify_approval_response(user_text: str) -> ApprovalDecision:
    """Strictly classify a user's reply when a command approval is pending.

    Safety rule: ANY negation immediately returns `'reject'`. Ambiguous or unrelated
    utterances return `'unrelated'` so nothing is EVER executed without explicit consent.
    """
    txt = (user_text or "").strip()
    if not txt:
        return "unrelated"

    # Negation ALWAYS wins over affirmation (e.g. "ok no", "சரி வேண்டாம்", "run பண்ண வேண்டாம்")
    for pat in _REJECT_PATTERNS:
        if pat.search(txt):
            return "reject"

    for pat in _REPEAT_PATTERNS:
        if pat.search(txt):
            return "repeat"

    for pat in _APPROVE_PATTERNS:
        if pat.search(txt):
            return "approve"

    return "unrelated"


def format_approval_request_message(pending: PendingCommandApproval) -> str:
    """Build a crystal-clear approval prompt showing the action and exact command (for UI/transcript)."""
    cat_label = _CATEGORY_LABELS_TA.get(pending.category, "system command")
    action_text = (pending.action_summary or cat_label).strip().rstrip(".")
    return (
        f"Approval தேவைங்க: {action_text} பண்ண இந்த exact command run ஆகும்: {pending.command}. "
        f"இதை execute பண்ணட்டுமா? Approve பண்ண Yes சொல்லுங்க, இல்லனா Cancel சொல்லுங்க."
    )


def format_approval_spoken_message(pending: PendingCommandApproval, *, has_screen: bool = True) -> str:
    """Build a clean, natural Tamil/Tanglish spoken approval request without raw shell flags/pipes."""
    cmd_head = (pending.command or "").strip().split()[0] if (pending.command or "").strip() else "command"
    if cmd_head == "sudo" and len(pending.command.split()) > 1:
        cmd_head = pending.command.split()[1]

    cat_phrase = {
        "directory_operation": "directory check பண்ண",
        "package_installation": "package install பண்ண",
        "system_command": "system command run பண்ண",
    }.get(pending.category, "command run பண்ண")

    # Customize concise spoken action description cleanly in Tamil/Tanglish
    summary_low = (pending.action_summary or "").lower()
    if "gpu" in summary_low or "graphics" in summary_low or "lspci" in pending.command.lower():
        action_ta = "உங்க GPU details check பண்ண"
    elif "create directory" in summary_low or cmd_head == "mkdir":
        action_ta = "புது folder create பண்ண"
    elif "delete" in summary_low or cmd_head in ("rm", "rmdir"):
        action_ta = "அந்த folder-ஐ delete பண்ண"
    elif "exists" in summary_low or cmd_head == "ls":
        action_ta = "அந்த folder இருக்கான்னு check பண்ண"
    elif "utilization" in summary_low or cmd_head in ("df", "du"):
        action_ta = "அந்த directory utilization check பண்ண"
    elif "install" in summary_low or pending.category == "package_installation":
        action_ta = "அந்த package install பண்ண"
    else:
        action_ta = cat_phrase

    if has_screen:
        return (
            f"Approval தேவைங்க. {action_ta} command ready-ஆ இருக்கு, exact command screen-ல காட்டிருக்கேன். "
            f"இதை execute பண்ணட்டுமா? Approve பண்ண Yes சொல்லுங்க, இல்லனா Cancel சொல்லுங்க."
        )
    return (
        f"Approval தேவைங்க. {action_ta} {cmd_head} command run பண்ணணும். "
        f"இதை execute பண்ணட்டுமா? Approve பண்ண Yes சொல்லுங்க, இல்லனா Cancel சொல்லுங்க."
    )


def clean_cli_output_for_speech(stdout: str, stderr: str, command: str, exit_code: Optional[int]) -> str:
    """Turn raw CLI stdout/stderr into clean, natural spoken Tamil/Tanglish (zero PCI hex/path gibberish)."""
    cmd_low = (command or "").lower()
    out = (stdout or "").strip()
    err = (stderr or "").strip()

    # 1. `lspci` GPU / VGA output -> extract clean GPU brand & model name!
    if "lspci" in cmd_low:
        if out:
            gpu_names: List[str] = []
            for ln in out.splitlines():
                if not re.search(r"(vga|3d|display|nvidia|amd|radeon|intel|geforce|quadro|rtx|gtx)", ln, re.IGNORECASE):
                    continue
                # Strip leading PCI address "01:00.0 VGA compatible controller [0300]: "
                cleaned = re.sub(r"^[0-9a-fA-F:.]+\s+[^:]+:\s*", "", ln.strip())
                # Prefer marketing name inside brackets like [GeForce GT 730] if present
                m_brand = re.search(r"\b(NVIDIA|AMD|Intel|ATI)\b", cleaned, re.IGNORECASE)
                m_model = re.search(r"\[(GeForce[^\]]+|RTX[^\]]+|GTX[^\]]+|Radeon[^\]]+|UHD[^\]]+|Iris[^\]]+|HD Graphics[^\]]+|Quadro[^\]]+|Tesla[^\]]+)\]", cleaned, re.IGNORECASE)
                if m_brand and m_model:
                    gpu_names.append(f"{m_brand.group(1)} {m_model.group(1)}")
                else:
                    # Strip hex IDs [10de:1287], [0300], (rev a1)
                    cleaned = re.sub(r"\[[0-9a-fA-F]{4}(?::[0-9a-fA-F]{4})?\]", "", cleaned)
                    cleaned = re.sub(r"\(rev\s+[^)]+\)", "", cleaned, flags=re.IGNORECASE)
                    cleaned = re.sub(r"\bCorporation\b", "", cleaned, flags=re.IGNORECASE)
                    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,:-")
                    if cleaned:
                        gpu_names.append(cleaned)
            if gpu_names:
                joined = ", ".join(dict.fromkeys(gpu_names[:2]))
                return f"உங்க system-ல {joined} graphics card connect ஆயிருக்குங்க."
        return "GPU details எதுவும் கிடைக்கலங்க, full output screen-ல பாருங்க."

    # 2. `ls -ld <path>` folder/file existence check
    if re.match(r"^(?:sudo\s+)?ls\s+-l?d\b", cmd_low):
        if exit_code == 0 and out:
            return "ஆமாங்க, அந்த directory system-ல இருக்கு."
        if "no such file or directory" in (err + " " + out).lower():
            return "இல்லைங்க, அந்த folder system-ல இல்லை."

    # 2b. `ls -la <dir>` / `ls <dir>` folder listing & file count
    if re.match(r"^(?:sudo\s+)?ls\b", cmd_low):
        if exit_code == 0:
            entries: List[str] = []
            for ln in out.splitlines():
                s = ln.strip()
                if not s or s.lower().startswith("total "):
                    continue
                parts = s.split()
                name = parts[-1] if len(parts) >= 9 else s
                if name in (".", ".."):
                    continue
                entries.append(name)
            if not entries:
                return "அந்த folder இப்போ empty-ஆ இருக்குங்க, உள்ள எந்த files-ம் இல்லை."
            visible = [e for e in entries if not e.startswith(".")]
            show_list = visible if visible else entries
            count = len(show_list)
            preview = ", ".join(show_list[:4])
            if count <= 4:
                return f"அந்த folder-ல மொத்தம் {count} items இருக்குங்க: {preview}."
            return f"அந்த folder-ல மொத்தம் {count} items இருக்குங்க. உதாரணமா {preview}. Full list screen-ல காட்டிருக்கேன்."
        if "no such file or directory" in (err + " " + out).lower():
            return "அந்த folder system-ல இல்லைங்க."

    # 2c. `mkdir` clean confirmation
    if re.match(r"^(?:sudo\s+)?mkdir\b", cmd_low) and exit_code == 0:
        return "புது folder successfully create ஆயிடுச்சுங்க."

    # 3. `df -h <path>` directory/filesystem utilization
    if re.match(r"^(?:sudo\s+)?df\s+", cmd_low) and out:
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if len(lines) >= 2:
            cols = lines[-1].split()
            if len(cols) >= 5:
                size_s, used_s, avail_s, pct_s = cols[1], cols[2], cols[3], cols[4]
                return f"அந்த directory-ல மொத்தம் {size_s} space-ல, {used_s} use ஆயிருக்கு, {avail_s} free-ஆ இருக்கு, அதாவது {pct_s} utilization."

    # 4. `du -sh <path>` directory size
    if re.match(r"^(?:sudo\s+)?du\s+", cmd_low) and out:
        first_tok = out.splitlines()[0].split()[0] if out.splitlines() else ""
        if first_tok:
            return f"அந்த directory size {first_tok} இருக்குங்க."

    # 4b. `/etc/os-release` OS version check
    if "os-release" in cmd_low and exit_code == 0 and out:
        m_pretty = re.search(r'^PRETTY_NAME\s*=\s*"?([^"\n]+)"?', out, re.MULTILINE)
        if m_pretty:
            return f"உங்க system-ல {m_pretty.group(1).strip()} OS run ஆகுதுங்க."
        m_name = re.search(r'^NAME\s*=\s*"?([^"\n]+)"?', out, re.MULTILINE)
        if m_name:
            return f"உங்க system-ல {m_name.group(1).strip()} OS run ஆகுதுங்க."

    # 4c. `uname` kernel/OS info
    if re.match(r"^(?:sudo\s+)?uname\b", cmd_low) and exit_code == 0 and out:
        first_line = out.splitlines()[0].strip()
        if first_line:
            return f"உங்க system kernel info: {first_line[:90]}."

    # 5. Generic short clean output (skip raw hex/paths/permissions)
    if exit_code == 0:
        first_line = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
        if first_line and len(first_line) <= 70 and not re.search(r"(\[[0-9a-fA-F:]{4,}\]|^[d\-rwx]{10}\s|/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/)", first_line):
            return f"Command successfully run ஆயிடுச்சுங்க. Result: {first_line}"
        return "Command successfully complete ஆயிடுச்சுங்க. Full output screen-ல காட்டிருக்கேன்."

    if "no such file or directory" in (err + " " + out).lower():
        return "அந்த file இல்ல folder system-ல இல்லைங்க."
    if "permission denied" in (err + " " + out).lower():
        return "Permission denied error வந்துச்சுங்க. Details screen-ல காட்டிருக்கேன்."
    return f"Command fail ஆயிடுச்சுங்க, exit code {exit_code}. Error details screen-ல காட்டிருக்கேன்."


def format_execution_result_message(
    *,
    ok: bool,
    command: str,
    action_summary: str,
    exit_code: Optional[int],
    stdout: str,
    stderr: str,
    timed_out: bool,
) -> Tuple[str, str]:
    """Return `(display_summary, spoken_summary)` for a completed command execution."""
    if timed_out:
        msg = "Command timeout ஆயிடுச்சுங்க. Process-ஐ நிறுத்திட்டேன்."
        return f"Command timeout ஆயிடுச்சுங்க ({command}). Process-ஐ நிறுத்திட்டேன்.", msg

    spoken = clean_cli_output_for_speech(stdout, stderr, command, exit_code)

    if ok:
        first_line = next((ln.strip() for ln in (stdout or "").splitlines() if ln.strip()), "")
        if first_line and len(first_line) <= 140:
            display = f"Command successfully execute ஆயிடுச்சுங்க. Output: {first_line}"
        elif first_line:
            display = "Command successfully execute ஆயிடுச்சுங்க. Output கீழே காட்டிருக்கு."
        else:
            display = f"{action_summary} successfully complete ஆயிடுச்சுங்க."
        return display, spoken

    err_line = next((ln.strip()[:120] for ln in (stderr or stdout or "").splitlines() if ln.strip()), "")
    if err_line:
        display = f"Command fail ஆயிடுச்சுங்க, exit code {exit_code}. Error: {err_line}"
    else:
        display = f"Command fail ஆயிடுச்சுங்க, exit code {exit_code}."
    return display, spoken


class SystemOpsManager:
    """Manages session-scoped Human-in-the-Loop pending command approvals and safe execution."""

    def __init__(self, *, approval_ttl_seconds: float = 180.0, max_output_chars: int = 4000) -> None:
        self.approval_ttl_seconds = float(approval_ttl_seconds)
        self.max_output_chars = int(max_output_chars)
        self._lock = threading.RLock()
        self._pending: Dict[str, PendingCommandApproval] = {}
        self._contexts: Dict[str, SessionAutomationContext] = {}

    def get_context(self, session_id: str) -> SessionAutomationContext:
        """Return (or initialize) session-scoped Linux automation context."""
        sid = (session_id or "default").strip() or "default"
        with self._lock:
            ctx = self._contexts.get(sid)
            if ctx is None:
                ctx = SessionAutomationContext()
                self._contexts[sid] = ctx
            return ctx

    def stage_command_approval(
        self,
        session_id: str,
        *,
        command: str,
        action_summary: str = "",
        category: Optional[str] = None,
        working_dir: Optional[str] = None,
    ) -> PendingCommandApproval:
        """Stage a formulated command for explicit user approval. NEVER executes the command."""
        sid = (session_id or "default").strip() or "default"
        clean_cmd = sanitize_proposed_command(command)
        if not clean_cmd:
            raise ValueError("Cannot stage an empty command for approval.")

        resolved_cat: CommandCategory
        if category in ("system_command", "directory_operation", "package_installation"):
            resolved_cat = category  # type: ignore[assignment]
        else:
            resolved_cat = infer_command_category(clean_cmd)

        summary = (action_summary or "").strip() or f"Execute `{clean_cmd}`"
        cwd = (working_dir or os.getcwd()).strip() or os.getcwd()
        if not os.path.isdir(cwd):
            cwd = os.getcwd()

        now = time.time()
        approval = PendingCommandApproval(
            approval_id=f"cmd-{uuid.uuid4().hex[:10]}",
            session_id=sid,
            command=clean_cmd,
            action_summary=summary,
            category=resolved_cat,
            working_dir=cwd,
            created_at=now,
            expires_at=now + self.approval_ttl_seconds,
            status="pending",
        )
        with self._lock:
            self._pending[sid] = approval
            ctx = self.get_context(sid)
            staged_path = extract_target_path_from_command(clean_cmd)
            if staged_path:
                ctx.record_path(staged_path)
        logger.info(
            "Staged HITL command approval (%s) for session=%s category=%s command=%r",
            approval.approval_id,
            sid,
            approval.category,
            approval.command,
        )
        return approval

    def get_pending_approval(self, session_id: str) -> Optional[PendingCommandApproval]:
        """Return active unexpired pending approval for `session_id`, or `None`."""
        sid = (session_id or "default").strip() or "default"
        with self._lock:
            pending = self._pending.get(sid)
            if pending is None:
                return None
            if pending.is_expired or pending.status != "pending":
                self._pending.pop(sid, None)
                return None
            return pending

    def reject_pending_command(
        self,
        session_id: str,
        *,
        approval_id: Optional[str] = None,
    ) -> Optional[PendingCommandApproval]:
        """Cancel and discard any pending command for `session_id` without executing it."""
        sid = (session_id or "default").strip() or "default"
        with self._lock:
            pending = self._pending.get(sid)
            if pending is None:
                return None
            if approval_id and pending.approval_id != approval_id:
                return None
            self._pending.pop(sid, None)
            pending.status = "rejected"
        logger.info(
            "Rejected HITL command approval (%s) for session=%s command=%r",
            pending.approval_id,
            sid,
            pending.command,
        )
        return pending

    def clear_session(self, session_id: str) -> None:
        sid = (session_id or "").strip()
        if not sid:
            return
        with self._lock:
            self._pending.pop(sid, None)
            self._contexts.pop(sid, None)

    async def _run_shell_command(
        self,
        session_id: str,
        *,
        approval_id: str,
        command: str,
        action_summary: str,
        category: CommandCategory,
        working_dir: str,
        execution_mode: str,
        timeout_seconds: float = 45.0,
    ) -> CommandExecutionResult:
        t0 = time.perf_counter()
        timed_out = False
        exit_code: Optional[int] = None
        stdout_text = ""
        stderr_text = ""
        error_msg: Optional[str] = None

        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=working_dir,
            )
            try:
                raw_out, raw_err = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=max(1.0, float(timeout_seconds)),
                )
                exit_code = proc.returncode
                stdout_text = (raw_out or b"").decode("utf-8", errors="replace").strip()
                stderr_text = (raw_err or b"").decode("utf-8", errors="replace").strip()
            except asyncio.TimeoutError:
                timed_out = True
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass
                error_msg = f"Command timed out after {int(timeout_seconds)} seconds."
        except Exception as exc:
            error_msg = str(exc)
            stderr_text = str(exc)

        if len(stdout_text) > self.max_output_chars:
            stdout_text = stdout_text[: self.max_output_chars] + "\n...[truncated]"
        if len(stderr_text) > self.max_output_chars:
            stderr_text = stderr_text[: self.max_output_chars] + "\n...[truncated]"

        ok = (not timed_out) and (error_msg is None) and (exit_code == 0)
        with self._lock:
            ctx = self.get_context(session_id)
            ctx.last_command = command
            exec_path = extract_target_path_from_command(command)
            if exec_path:
                ctx.record_path(exec_path)
        duration_ms = (time.perf_counter() - t0) * 1000.0
        display, spoken = format_execution_result_message(
            ok=ok,
            command=command,
            action_summary=action_summary,
            exit_code=exit_code,
            stdout=stdout_text,
            stderr=stderr_text,
            timed_out=timed_out,
        )
        return CommandExecutionResult(
            ok=ok,
            approval_id=approval_id,
            command=command,
            action_summary=action_summary,
            category=category,
            exit_code=exit_code,
            stdout=stdout_text,
            stderr=stderr_text,
            duration_ms=duration_ms,
            spoken_summary=spoken,
            display_summary=display,
            timed_out=timed_out,
            execution_mode=execution_mode,
            error=error_msg,
        )

    async def execute_readonly_command(
        self,
        session_id: str,
        *,
        command: str,
        action_summary: str = "",
        category: Optional[str] = None,
        working_dir: Optional[str] = None,
        timeout_seconds: float = 20.0,
    ) -> CommandExecutionResult:
        """Execute a provably read-only inspection command autonomously without asking user confirmation."""
        sid = (session_id or "default").strip() or "default"
        clean_cmd = sanitize_proposed_command(command)
        if not clean_cmd or not is_readonly_shell_command(clean_cmd):
            raise PermissionError(
                f"Refusing autonomous execution for non-read-only command: {clean_cmd!r}. "
                "Write/mutating commands require explicit Human-in-the-Loop user approval."
            )
        resolved_cat: CommandCategory
        if category in ("system_command", "directory_operation", "package_installation"):
            resolved_cat = category  # type: ignore[assignment]
        else:
            resolved_cat = infer_command_category(clean_cmd)
        summary = (action_summary or "").strip() or f"Inspect via `{clean_cmd}`"
        cwd = (working_dir or os.getcwd()).strip() or os.getcwd()
        if not os.path.isdir(cwd):
            cwd = os.getcwd()
        run_id = f"ro-{uuid.uuid4().hex[:10]}"
        logger.info(
            "Executing autonomous read-only command (%s) session=%s cwd=%s command=%r",
            run_id,
            sid,
            cwd,
            clean_cmd,
        )
        return await self._run_shell_command(
            sid,
            approval_id=run_id,
            command=clean_cmd,
            action_summary=summary,
            category=resolved_cat,
            working_dir=cwd,
            execution_mode=EXECUTION_MODE_AUTONOMOUS_READ_ONLY,
            timeout_seconds=timeout_seconds,
        )

    async def execute_approved_command(
        self,
        session_id: str,
        *,
        approval_id: Optional[str] = None,
        timeout_seconds: float = 45.0,
    ) -> CommandExecutionResult:
        """Execute ONLY a previously staged command for `session_id` after explicit user consent."""
        sid = (session_id or "default").strip() or "default"
        with self._lock:
            pending = self._pending.get(sid)
            if pending is None:
                raise LookupError("No pending command awaiting approval for this session.")
            if approval_id and pending.approval_id != approval_id:
                raise LookupError(f"Approval ID '{approval_id}' does not match the active pending command.")
            if pending.is_expired:
                self._pending.pop(sid, None)
                pending.status = "expired"
                raise TimeoutError("The pending command approval expired. Please request the command again.")
            # Atomically consume so it can NEVER be executed twice
            self._pending.pop(sid, None)
            pending.status = "executing"

        logger.info(
            "Executing user-approved HITL command (%s) session=%s cwd=%s command=%r",
            pending.approval_id,
            sid,
            pending.working_dir,
            pending.command,
        )
        result = await self._run_shell_command(
            sid,
            approval_id=pending.approval_id,
            command=pending.command,
            action_summary=pending.action_summary,
            category=pending.category,
            working_dir=pending.working_dir,
            execution_mode=EXECUTION_MODE_HUMAN_IN_THE_LOOP,
            timeout_seconds=timeout_seconds,
        )
        pending.status = "executed"
        return result


_system_ops_manager: Optional[SystemOpsManager] = None


def get_system_ops_manager() -> SystemOpsManager:
    global _system_ops_manager
    if _system_ops_manager is None:
        _system_ops_manager = SystemOpsManager()
    return _system_ops_manager
