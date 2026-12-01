"""Isolated Code-Execution Sandbox for Challenge 10.

Runs agent-generated Python code with:
- No network access by default (`allow_network=False`)
- A single mounted/confined working directory (`workdir`)
- Blocks access to user home directory, sensitive host paths (`/etc`, `/root`), and subprocesses
- Prefers Docker (`--network none --read-only --cap-drop ALL -v <workdir>:/workspace`) when the
  Docker daemon is reachable, with a hardened OS/Python runtime jail fallback when running without
  Docker socket permissions.
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Dict, Literal, Optional

SandboxBackend = Literal["auto", "docker", "isolated_python"]

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_WORKDIR_ROOT = BASE_DIR / "harness_store" / "workdirs"


@dataclass
class SandboxResult:
    """Structured result returned by executing code in the sandbox."""

    ok: bool
    backend_used: str
    workdir: str
    stdout: str
    stderr: str
    exit_code: int
    blocked_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "backend_used": self.backend_used,
            "workdir": self.workdir,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "exit_code": self.exit_code,
            "blocked_reason": self.blocked_reason,
        }


def is_docker_available() -> bool:
    """Return True only if docker CLI exists and current user can talk to Docker daemon."""
    if not shutil.which("docker"):
        return False
    try:
        proc = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        return proc.returncode == 0
    except Exception:
        return False


# Hardened Python preamble executed in a fresh isolated subprocess (`python -I`).
# It blocks networking, process spawning, ctypes, and filesystem access outside `WORKDIR`.
_ISOLATED_RUNNER_PREAMBLE = r'''
import builtins
import io
import os
import pathlib
import resource
import socket
import sys

WORKDIR = pathlib.Path(os.environ.pop("SANDBOX_WORKDIR")).resolve()
ALLOW_NETWORK = os.environ.pop("SANDBOX_ALLOW_NETWORK", "0") == "1"
MAX_CPU = int(os.environ.pop("SANDBOX_MAX_CPU", "10"))
USER_CODE_B64 = os.environ.pop("SANDBOX_CODE_B64")

# 1. OS resource caps
try:
    resource.setrlimit(resource.RLIMIT_CPU, (MAX_CPU, MAX_CPU))
    resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 * 1024, 10 * 1024 * 1024))
except Exception:
    pass

# Allow importing standard library modules only from Python's stdlib prefix (read-only)
STDLIB_ROOTS = [
    pathlib.Path(sys.prefix).resolve(),
    pathlib.Path(sys.base_prefix).resolve(),
    pathlib.Path(sys.executable).resolve().parent.parent,
]

def _is_within(path: pathlib.Path, root: pathlib.Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False

def _assert_allowed_path(raw_path, write: bool = False) -> pathlib.Path:
    if isinstance(raw_path, int):
        raise PermissionError("Raw file descriptors are blocked in sandbox")
    candidate = pathlib.Path(os.fspath(raw_path))
    if not candidate.is_absolute():
        resolved = (WORKDIR / candidate).resolve()
    else:
        resolved = candidate.resolve()

    if _is_within(resolved, WORKDIR):
        return resolved

    if not write and any(_is_within(resolved, root) for root in STDLIB_ROOTS):
        return resolved

    raise PermissionError(
        f"Sandbox filesystem policy blocked access to '{raw_path}' (resolved: '{resolved}'). "
        f"Only the single mounted working directory '{WORKDIR}' is accessible; home directory and host paths are forbidden."
    )

# 2. Disable network sockets when allow_network=False
if not ALLOW_NETWORK:
    class _BlockedSocket:
        def __init__(self, *args, **kwargs):
            raise PermissionError("Network access is disabled inside sandbox (no-network mode)")
        def __call__(self, *args, **kwargs):
            raise PermissionError("Network access is disabled inside sandbox (no-network mode)")

    def _blocked_net(*args, **kwargs):
        raise PermissionError("Network access is disabled inside sandbox (no-network mode)")

    socket.socket = _BlockedSocket
    socket.create_connection = _blocked_net
    socket.getaddrinfo = _blocked_net
    import urllib.request
    urllib.request.urlopen = _blocked_net
    import http.client
    http.client.HTTPConnection = _BlockedSocket
    http.client.HTTPSConnection = _BlockedSocket

# 3. Block subprocess / shell / foreign memory escape
_BLOCKED_MODULES = {"subprocess", "pty", "ctypes", "multiprocessing"}
_orig_import = builtins.__import__
def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    top = name.split(".")[0]
    if top in _BLOCKED_MODULES:
        raise PermissionError(f"Importing '{name}' is blocked inside sandbox")
    return _orig_import(name, globals, locals, fromlist, level)
builtins.__import__ = _safe_import

def _blocked_exec(*args, **kwargs):
    raise PermissionError("Process execution is blocked inside sandbox")

os.system = _blocked_exec
os.popen = _blocked_exec
if hasattr(os, "fork"):
    os.fork = _blocked_exec
for _attr in ("spawnl", "spawnle", "spawnlp", "spawnv", "spawnve", "spawnvp", "execl", "execv", "execve"):
    if hasattr(os, _attr):
        setattr(os, _attr, _blocked_exec)

# 4. Jail file & directory operations to WORKDIR
_orig_open = builtins.open
_orig_io_open = io.open
_orig_os_open = os.open
_orig_listdir = os.listdir
_orig_scandir = os.scandir
_orig_stat = os.stat
_orig_mkdir = os.mkdir
_orig_makedirs = os.makedirs
_orig_remove = os.remove
_orig_unlink = os.unlink

def _is_write_mode(mode) -> bool:
    if isinstance(mode, str):
        return any(ch in mode for ch in ("w", "a", "x", "+"))
    return True

def _safe_open(file, mode="r", *args, **kwargs):
    resolved = _assert_allowed_path(file, write=_is_write_mode(mode))
    return _orig_open(resolved, mode, *args, **kwargs)

def _safe_os_open(path, flags, *args, **kwargs):
    write = bool(flags & (getattr(os, "O_WRONLY", 1) | getattr(os, "O_RDWR", 2) | getattr(os, "O_CREAT", 0) | getattr(os, "O_TRUNC", 0)))
    resolved = _assert_allowed_path(path, write=write)
    return _orig_os_open(resolved, flags, *args, **kwargs)

def _safe_listdir(path="."):
    return _orig_listdir(_assert_allowed_path(path, write=False))

def _safe_scandir(path="."):
    return _orig_scandir(_assert_allowed_path(path, write=False))

def _safe_stat(path, *args, **kwargs):
    return _orig_stat(_assert_allowed_path(path, write=False), *args, **kwargs)

def _safe_mkdir(path, *args, **kwargs):
    return _orig_mkdir(_assert_allowed_path(path, write=True), *args, **kwargs)

def _safe_makedirs(name, *args, **kwargs):
    return _orig_makedirs(_assert_allowed_path(name, write=True), *args, **kwargs)

def _safe_remove(path, *args, **kwargs):
    return _orig_remove(_assert_allowed_path(path, write=True), *args, **kwargs)

builtins.open = _safe_open
io.open = _safe_open
os.open = _safe_os_open
os.listdir = _safe_listdir
os.scandir = _safe_scandir
os.stat = _safe_stat
os.mkdir = _safe_mkdir
os.makedirs = _safe_makedirs
os.remove = _safe_remove
os.unlink = _safe_remove

_orig_path_open = pathlib.Path.open
_orig_path_iterdir = pathlib.Path.iterdir
_orig_path_glob = pathlib.Path.glob
_orig_path_rglob = pathlib.Path.rglob
_orig_path_exists = pathlib.Path.exists
_orig_path_read_text = pathlib.Path.read_text
_orig_path_read_bytes = pathlib.Path.read_bytes
_orig_path_write_text = pathlib.Path.write_text
_orig_path_write_bytes = pathlib.Path.write_bytes

def _safe_path_open(self, mode="r", *args, **kwargs):
    resolved = _assert_allowed_path(self, write=_is_write_mode(mode))
    return _orig_path_open(resolved, mode, *args, **kwargs)

def _safe_path_iterdir(self):
    resolved = _assert_allowed_path(self, write=False)
    return _orig_path_iterdir(resolved)

def _safe_path_glob(self, pattern):
    resolved = _assert_allowed_path(self, write=False)
    return _orig_path_glob(resolved, pattern)

def _safe_path_rglob(self, pattern):
    resolved = _assert_allowed_path(self, write=False)
    return _orig_path_rglob(resolved, pattern)

def _safe_path_exists(self):
    resolved = _assert_allowed_path(self, write=False)
    return _orig_path_exists(resolved)

def _safe_path_read_text(self, *args, **kwargs):
    resolved = _assert_allowed_path(self, write=False)
    return _orig_path_read_text(resolved, *args, **kwargs)

def _safe_path_read_bytes(self):
    resolved = _assert_allowed_path(self)
    return _orig_path_read_bytes(resolved)

def _safe_path_write_text(self, *args, **kwargs):
    resolved = _assert_allowed_path(self, write=True)
    return _orig_path_write_text(resolved, *args, **kwargs)

def _safe_path_write_bytes(self, *args, **kwargs):
    resolved = _assert_allowed_path(self, write=True)
    return _orig_path_write_bytes(resolved, *args, **kwargs)

pathlib.Path.open = _safe_path_open
pathlib.Path.iterdir = _safe_path_iterdir
pathlib.Path.glob = _safe_path_glob
pathlib.Path.rglob = _safe_path_rglob
pathlib.Path.exists = _safe_path_exists
pathlib.Path.read_text = _safe_path_read_text
pathlib.Path.read_bytes = _safe_path_read_bytes
pathlib.Path.write_text = _safe_path_write_text
pathlib.Path.write_bytes = _safe_path_write_bytes

import base64
os.chdir(WORKDIR)
_code = base64.b64decode(USER_CODE_B64).decode("utf-8")
_ns = {"__name__": "__main__", "WORKDIR": str(WORKDIR)}
exec(compile(_code, "<sandbox>", "exec"), _ns, _ns)
'''


class CodeSandbox:
    """Executes Python code isolated from host filesystem, secrets, and network."""

    def __init__(
        self,
        workdir: Optional[Path] = None,
        allow_network: bool = False,
        backend: SandboxBackend = "auto",
        docker_image: str = "python:3.10-slim",
        timeout_seconds: int = 12,
    ):
        self.workdir = Path(workdir or (DEFAULT_WORKDIR_ROOT / "default")).resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.allow_network = allow_network
        self.backend = backend
        self.docker_image = docker_image
        self.timeout_seconds = timeout_seconds

    def stage_file(self, src_path: Path, dest_name: Optional[str] = None) -> Path:
        """Copy an allowed input dataset (e.g., catalog.csv) into the mounted workdir."""
        src = Path(src_path).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Source file not found for staging: {src}")
        target = self.workdir / (dest_name or src.name)
        shutil.copy2(src, target)
        return target

    def resolve_backend(self) -> str:
        if self.backend == "docker":
            return "docker"
        if self.backend == "isolated_python":
            return "isolated_python"
        return "docker" if is_docker_available() else "isolated_python"

    def run_python(self, code: str) -> SandboxResult:
        selected = self.resolve_backend()
        if selected == "docker":
            return self._run_docker(code)
        return self._run_isolated_python(code)

    def _run_docker(self, code: str) -> SandboxResult:
        cmd = [
            "docker",
            "run",
            "--rm",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--memory",
            "256m",
            "--cpus",
            "1.0",
            "--pids-limit",
            "64",
            "-e",
            "HOME=/workspace",
            "-v",
            f"{self.workdir}:/workspace:rw",
            "-w",
            "/workspace",
        ]
        if not self.allow_network:
            cmd.extend(["--network", "none"])
        cmd.extend([self.docker_image, "python", "-I", "-u", "-c", code])

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
            return SandboxResult(
                ok=(proc.returncode == 0),
                backend_used="docker",
                workdir=str(self.workdir),
                stdout=proc.stdout[:8000],
                stderr=proc.stderr[:4000],
                exit_code=proc.returncode,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(
                ok=False,
                backend_used="docker",
                workdir=str(self.workdir),
                stdout="",
                stderr=f"Sandbox execution timed out after {self.timeout_seconds}s.",
                exit_code=124,
                blocked_reason="timeout",
            )

    def _run_isolated_python(self, code: str) -> SandboxResult:
        import base64

        encoded = base64.b64encode(code.encode("utf-8")).decode("ascii")
        clean_env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": "/nonexistent_sandbox_home",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "SANDBOX_WORKDIR": str(self.workdir),
            "SANDBOX_ALLOW_NETWORK": "1" if self.allow_network else "0",
            "SANDBOX_MAX_CPU": str(max(1, self.timeout_seconds)),
            "SANDBOX_CODE_B64": encoded,
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-u", "-c", _ISOLATED_RUNNER_PREAMBLE],
                cwd=str(self.workdir),
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
            blocked_reason = ""
            if proc.returncode != 0 and "PermissionError" in proc.stderr:
                blocked_reason = "sandbox_security_policy"
            return SandboxResult(
                ok=(proc.returncode == 0),
                backend_used="isolated_python",
                workdir=str(self.workdir),
                stdout=proc.stdout[:8000],
                stderr=proc.stderr[:4000],
                exit_code=proc.returncode,
                blocked_reason=blocked_reason,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(
                ok=False,
                backend_used="isolated_python",
                workdir=str(self.workdir),
                stdout="",
                stderr=f"Sandbox execution timed out after {self.timeout_seconds}s.",
                exit_code=124,
                blocked_reason="timeout",
            )
