#!/bin/zsh
cd "${0:A:h}" || exit 1
# Launch in the current login session only. No login item or system service.
exec /usr/bin/python3 - "$@" <<'PY'
import json
import socket
import subprocess
import sys
import time
from app import LOCAL, MODELS, ROOT, RUNTIME

url = "http://127.0.0.1:18765"
label = "local.switchboard.wsp-demo.18765"
log = str(RUNTIME / "switchboard.log")


def ready():
    try:
        with LOCAL.open(url + "/status", timeout=4) as r:
            state = json.load(r)
    except OSError:
        try:
            with socket.create_connection(("127.0.0.1", 18765), timeout=1):
                pass
        except OSError:
            return False
        if managed():
            return False
        raise SystemExit("Port 18765 is busy. No new server started.")
    except ValueError:
        raise SystemExit("Unexpected reply on port 18765. No new server started.")
    if state.get("models") != MODELS:
        raise SystemExit("Another app is using port 18765. Left it running.")
    return set(MODELS.values()).issubset(state.get("available", []))


def managed():
    return (
        subprocess.run(
            ["/bin/launchctl", "list", label], capture_output=True
        ).returncode
        == 0
    )


def start():
    RUNTIME.mkdir(exist_ok=True)
    subprocess.run(
        [
            "/bin/launchctl",
            "submit",
            "-l",
            label,
            "-o",
            log,
            "-e",
            log,
            "--",
            "/bin/zsh",
            "-c",
            'cd "$1" && exec /usr/bin/python3 -u app.py',
            "switchboard",
            str(ROOT),
        ],
        check=True,
    )


if not ready():
    started = False
    print("Waiting for Switchboard and oMLX…", flush=True)
    deadline = time.monotonic() + 130
    while not ready():
        # A previous job can still be unloading after its sockets close.
        if not started and not managed():
            started = True
            start()
        if time.monotonic() >= deadline:
            if started:
                subprocess.run(["/bin/launchctl", "remove", label], check=False)
            raise SystemExit(f"Startup timed out. See {log} and runtime/omlx.log.")
        time.sleep(0.5)
print("Switchboard is ready at", url)
if "--no-open" not in sys.argv:
    subprocess.run(["/usr/bin/open", url], check=True)
PY
