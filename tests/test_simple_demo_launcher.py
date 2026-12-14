from __future__ import annotations

import os
from pathlib import Path
import subprocess


def test_simple_demo_launcher_uses_configured_python_and_enables_demo_mode(tmp_path):
    project = Path(__file__).resolve().parents[1]
    launcher = project / "run_simple_demo.cmd"
    capture = tmp_path / "launcher-capture.txt"
    fake_python = tmp_path / "python-shim.cmd"
    fake_python.write_text(
        '@echo off\r\n'
        '> "%IDENTITYGUARD_LAUNCH_CAPTURE%" echo demo=%IDENTITYGUARD_LOCAL_DEMO%\r\n'
        '>> "%IDENTITYGUARD_LAUNCH_CAPTURE%" echo args=%*\r\n'
        '>> "%IDENTITYGUARD_LAUNCH_CAPTURE%" echo cwd=%CD%\r\n',
        encoding="ascii",
    )
    env = os.environ.copy()
    env["IDENTITYGUARD_PYTHON"] = str(fake_python)
    env["IDENTITYGUARD_LAUNCH_CAPTURE"] = str(capture)

    completed = subprocess.run(
        ["cmd.exe", "/d", "/c", str(launcher)], cwd=project, env=env,
        capture_output=True, text=True, timeout=10, check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert capture.read_text(encoding="ascii").splitlines() == [
        "demo=1",
        "args=-B -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501",
        f"cwd={project}",
    ]
