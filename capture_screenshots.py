"""Capture actual rendered screens in a clean temporary copy. No data is copied."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from playwright.sync_api import sync_playwright
from launch_local import free_port

ROOT = Path(__file__).resolve().parent
TABS = ("ENROLL", "TRAIN", "VERIFY", "COMMANDS", "RESULTS", "GUIDE", "FINGERPRINT", "LIVE CANDIDATE LAB")

def main():
    with tempfile.TemporaryDirectory(prefix="identityguard-screenshot-") as folder:
        stage = Path(folder)
        for file in ROOT.glob("*.py"):
            shutil.copy2(file, stage / file.name)
        shutil.copytree(ROOT / "biometric", stage / "biometric", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        port = free_port()
        env = os.environ.copy()
        env["IDENTITYGUARD_LOCAL_DEMO"] = "1"
        url = f"http://127.0.0.1:{port}"
        print("Starting isolated, empty-data screenshot session:", url, flush=True)
        with (stage / "server.log").open("w", encoding="utf-8") as log:
            server = subprocess.Popen([sys.executable, "-B", "-m", "streamlit", "run", "app.py", "--server.address", "127.0.0.1", "--server.port", str(port), "--server.headless", "true"], cwd=stage, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                for _ in range(90):
                    if server.poll() is not None:
                        raise RuntimeError("Streamlit exited before rendering")
                    try:
                        with urllib.request.urlopen(url + "/_stcore/health", timeout=1) as response:
                            if response.status == 200:
                                break
                    except OSError:
                        time.sleep(1)
                else:
                    raise RuntimeError("Streamlit did not become ready")
                out = ROOT / "docs" / "screenshots"
                out.mkdir(parents=True, exist_ok=True)
                with sync_playwright() as p:
                    browser = p.chromium.launch(channel="msedge", headless=True)
                    page = browser.new_page(viewport={"width": 1600, "height": 1050}, device_scale_factor=1)
                    page.goto(url, wait_until="domcontentloaded")
                    page.get_by_role("tab").first.wait_for(timeout=120000)
                    for i, tab in enumerate(TABS, 1):
                        page.get_by_role("tab", name=f"{i:02d} · {tab}", exact=True).click(timeout=30000)
                        page.wait_for_timeout(1200)
                        if page.locator('[data-testid="stException"]').count():
                            raise RuntimeError("Streamlit exception: " + page.locator('[data-testid="stException"]').first.inner_text()[:400])
                        page.evaluate("window.scrollTo(0,0)")
                        file = out / f"{i:02d}-{tab.lower().replace(' ', '-')}.png"
                        page.screenshot(path=str(file), animations="disabled")
                        print("CAPTURED:", file, flush=True)
                    browser.close()
                readme = ROOT / "README.md"
                if readme.exists():
                    text = readme.read_text(encoding="utf-8")
                    text = text.split("\n<!-- SCREENSHOTS-BEGIN -->", 1)[0].rstrip()
                    links = [f"![{tab.title()}](docs/screenshots/{i:02d}-{tab.lower().replace(' ', '-')}.png)" for i, tab in enumerate(TABS, 1)]
                    readme.write_text(text + "\n\n<!-- SCREENSHOTS-BEGIN -->\n## Interface gallery (clean local run)\n\n" + "\n\n".join(links) + "\n<!-- SCREENSHOTS-END -->\n", encoding="utf-8")
                print("DONE. Review all screenshots before publishing.", flush=True)
            except Exception:
                log.flush()
                print((stage / "server.log").read_text(encoding="utf-8", errors="replace")[-5000:])
                raise
            finally:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()

if __name__ == "__main__":
    main()
