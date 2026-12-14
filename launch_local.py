import os
from pathlib import Path
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def free_port():
    for port in range(8503, 8600):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("No local demo port is available")

if __name__ == "__main__":
    port = free_port()
    env = os.environ.copy()
    env["IDENTITYGUARD_LOCAL_DEMO"] = "1"
    print(f"IdentityGuard classroom interface: http://127.0.0.1:{port}", flush=True)
    raise SystemExit(subprocess.call([sys.executable, "-B", "-m", "streamlit", "run", "app.py", "--server.address", "127.0.0.1", "--server.port", str(port)], cwd=ROOT, env=env))
