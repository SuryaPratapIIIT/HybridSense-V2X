"""
run_all.py — Orchestrator for HybridSense-V2X.

Starts all components in dependency order:
  1. MEC Server      — WebSocket ws://127.0.0.1:8765 + Health http://127.0.0.1:8766/health
  2. RSU Broadcaster — Bridges MEC WS → UDP multicast 239.0.0.1:5005
  3. Vehicle Client  — Receives UDP multicast, auto-falls back to onboard
  4. Cloud Uploader  — Writes VehicleState to SQLite every 5 s
  5. Dashboard HTTP  — Serves dashboard/ on http://localhost:8080  ← open this in browser

Press Ctrl+C to stop everything cleanly.
"""

import os
import sys
import time
import signal
import subprocess
import threading
import http.server
import functools
from pathlib import Path

# ── Project root on sys.path ──────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# ── ANSI helpers (Windows 10+ with ENABLE_VIRTUAL_TERMINAL_PROCESSING) ────────
try:
    import ctypes
    ctypes.windll.kernel32.SetConsoleMode(
        ctypes.windll.kernel32.GetStdHandle(-11), 7
    )
except Exception:
    pass

RESET   = "\033[0m"
BOLD    = "\033[1m"
GREEN   = "\033[32m"
YELLOW  = "\033[33m"
CYAN    = "\033[36m"
RED     = "\033[31m"
MAGENTA = "\033[35m"


def banner() -> None:
    print(f"""
{MAGENTA}{BOLD}
╔══════════════════════════════════════════════════════════╗
║         HybridSense-V2X — Smart Traffic System          ║
║   YOLOv8 · IoU Tracker · Kalman · V2X · MEC · Live UI  ║
╚══════════════════════════════════════════════════════════╝
{RESET}""")


# ── Environment passed to every subprocess ────────────────────────────────────
BASE_ENV = {
    **os.environ,
    "PYTHONPATH":        str(ROOT),
    "PYTHONUNBUFFERED":  "1",
    # Prevent ultralytics/YOLO from making network calls at import time
    "ULTRALYTICS_OFFLINE": "1",
    "YOLO_OFFLINE":        "1",
    "YOLO_TELEMETRY":      "False",
}

# ── Component registry ────────────────────────────────────────────────────────
# (label, script_relative_to_ROOT, startup_delay_s)
COMPONENTS = [
    ("MEC Server",      "mec/mec_server.py",         3.0),
    ("RSU Broadcaster", "rsu/rsu_broadcaster.py",    1.0),
    ("Vehicle Client",  "vehicle/vehicle_client.py", 0.5),
    ("Cloud Uploader",  "cloud/uploader.py",         0.5),
]

_processes: list[subprocess.Popen] = []
_stop_event = threading.Event()


# ── Dashboard HTTP server (serves dashboard/ over http://localhost:8080) ──────
DASHBOARD_PORT = 8080

def _start_dashboard_http_server() -> None:
    """Serve the dashboard/ directory over HTTP to avoid file:// restrictions."""
    import os as _os
    dashboard_dir = str(ROOT / "dashboard")

    class _Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=dashboard_dir, **kwargs)

        def log_message(self, *args):
            pass  # suppress access log noise

    try:
        srv = http.server.HTTPServer(("127.0.0.1", DASHBOARD_PORT), _Handler)
        print(f"{CYAN}  📊 Dashboard HTTP server ready: http://localhost:{DASHBOARD_PORT}{RESET}")
        srv.serve_forever()
    except OSError as e:
        print(f"{YELLOW}  ⚠  Dashboard HTTP server failed (port {DASHBOARD_PORT} busy?): {e}{RESET}")


# ── Subprocess helpers ────────────────────────────────────────────────────────
def _stream_output(proc: subprocess.Popen, label: str, color: str) -> None:
    """Stream a process's stdout to terminal with a prefix label."""
    prefix = f"{color}[{label}]{RESET} "
    try:
        for raw in proc.stdout:
            line = raw.rstrip()
            if line:
                print(f"{prefix}{line}")
    except Exception:
        pass


def _start_proc(label: str, script: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, str(ROOT / script)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(ROOT),
        env=BASE_ENV,
    )


def _monitor(proc: subprocess.Popen, label: str, script: str) -> None:
    """Restart a component if it crashes (unless shutdown requested)."""
    colors = [GREEN, CYAN, YELLOW, MAGENTA]
    idx    = [s for _, s, _ in COMPONENTS].index(script)
    color  = colors[idx % len(colors)]

    while not _stop_event.is_set():
        rc = proc.wait()
        if _stop_event.is_set():
            break
        print(f"{YELLOW}⚠  {label} exited (rc={rc}) — restarting in 3 s…{RESET}")
        time.sleep(3)
        if _stop_event.is_set():
            break
        proc = _start_proc(label, script)
        _processes.append(proc)
        t = threading.Thread(target=_stream_output, args=(proc, label, color), daemon=True)
        t.start()


# ── Shutdown ──────────────────────────────────────────────────────────────────
def shutdown(signum=None, frame=None) -> None:
    print(f"\n{YELLOW}{BOLD}Shutting down HybridSense-V2X…{RESET}")
    _stop_event.set()
    for proc in _processes:
        try: proc.terminate()
        except OSError: pass
    time.sleep(1)
    for proc in _processes:
        try: proc.kill()
        except OSError: pass
    print(f"{GREEN}All processes stopped. Goodbye!{RESET}")
    sys.exit(0)


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    banner()
    signal.signal(signal.SIGINT,  shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # 1. Start dashboard HTTP server in a daemon thread
    print(f"{CYAN}▶  Starting Dashboard HTTP server on port {DASHBOARD_PORT}…{RESET}")
    t_http = threading.Thread(target=_start_dashboard_http_server, daemon=True)
    t_http.start()
    time.sleep(0.5)

    # 2. Start each backend component
    colors = [GREEN, CYAN, YELLOW, MAGENTA]
    for idx, (label, script, delay) in enumerate(COMPONENTS):
        color = colors[idx % len(colors)]
        print(f"{color}▶  Starting {BOLD}{label}{RESET}{color} ({script})…{RESET}")

        proc = _start_proc(label, script)
        _processes.append(proc)

        t_out = threading.Thread(target=_stream_output, args=(proc, label, color), daemon=True)
        t_out.start()

        t_mon = threading.Thread(target=_monitor, args=(proc, label, script), daemon=True)
        t_mon.start()

        print(f"   {color}✓  {label} started (PID {proc.pid}){RESET}")
        print(f"   Waiting {delay:.1f}s before next component…")
        time.sleep(delay)

    print(f"""
{GREEN}{BOLD}══════════════════════════════════════════════════
  ✅  All components running!
══════════════════════════════════════════════════{RESET}

  {CYAN}🌐 OPEN THIS IN YOUR BROWSER → http://localhost:{DASHBOARD_PORT}{RESET}
  {CYAN}🔌 MEC WebSocket  →  ws://127.0.0.1:8765{RESET}
  {CYAN}❤️  Health check  →  http://127.0.0.1:8766/health{RESET}
  {CYAN}📡 V2X UDP        →  239.0.0.1:5005 (multicast){RESET}
  {CYAN}🗄️  Cloud DB      →  cloud/traffic_data.db{RESET}

  {YELLOW}NOTE: First run loads YOLOv8 — wait ~30s for live detections.
        Dashboard starts in ONBOARD mode, switches to ROADSIDE
        once YOLO warms up and MEC publishes real vehicle states.{RESET}

{YELLOW}Press Ctrl+C to stop all components.{RESET}
""")

    # Block main thread until Ctrl+C
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        shutdown()


if __name__ == "__main__":
    main()
