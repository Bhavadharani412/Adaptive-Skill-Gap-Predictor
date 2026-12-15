"""
Captures high-resolution retina screenshots of the live ASGP React + FastAPI
application for the product launch video.
"""
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "screens"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def wait_for_http(url: str, timeout: float = 45.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status < 400:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for {url}")


def main() -> None:
    backend_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    frontend_proc = subprocess.Popen(
        ["npm.cmd", "run", "dev", "--", "--host", "127.0.0.1", "--port", "5173", "--strictPort"],
        cwd=str(ROOT / "frontend"),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        wait_for_http("http://127.0.0.1:8000/api/health", timeout=45.0)
        wait_for_http("http://127.0.0.1:5173", timeout=45.0)
        time.sleep(1.0)

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                viewport={"width": 1440, "height": 900},
                device_scale_factor=2,
            )
            page = context.new_page()
            page.goto("http://127.0.0.1:5173", wait_until="networkidle")
            page.wait_for_timeout(1200)

            # 1. Dashboard
            page.screenshot(path=str(OUT_DIR / "screen_dashboard.png"), full_page=False)
            print("Captured screen_dashboard.png")

            # 2. Skill Gaps
            page.locator("button.nav-item", has_text="Skill Gaps").click()
            page.wait_for_load_state("networkidle")
            page.wait_for_timeout(1200)
            page.screenshot(path=str(OUT_DIR / "screen_gaps.png"), full_page=False)
            print("Captured screen_gaps.png")

            # 3. Recommendations (Policy D: Contextual Bandit)
            page.locator("button.nav-item", has_text="Recommendations").click()
            page.wait_for_load_state("networkidle")
            page.wait_for_timeout(1200)
            page.screenshot(path=str(OUT_DIR / "screen_recommendations.png"), full_page=False)
            print("Captured screen_recommendations.png")

            # 4. Simulator (run a live Policy D episode!)
            page.locator("button.nav-item", has_text="Simulator").click()
            page.wait_for_load_state("networkidle")
            page.wait_for_timeout(800)
            run_btn = page.locator("button", has_text="Run Simulation Episode")
            if run_btn.count() > 0:
                run_btn.first.click()
                page.wait_for_timeout(2000)
                page.evaluate("window.scrollTo(0, 360)")
                page.wait_for_timeout(500)
            page.screenshot(path=str(OUT_DIR / "screen_simulator.png"), full_page=False)
            print("Captured screen_simulator.png")

            # 5. Experiments (Tab 2: Policy Evaluations & Wilcoxon Tests)
            page.locator("button.nav-item", has_text="Experiments").click()
            page.wait_for_load_state("networkidle")
            page.wait_for_timeout(800)
            tab2 = page.locator("button.tab-btn", has_text="Policy Evaluations")
            if tab2.count() > 0:
                tab2.first.click()
                page.wait_for_timeout(800)
            page.screenshot(path=str(OUT_DIR / "screen_experiments.png"), full_page=False)
            print("Captured screen_experiments.png")

            browser.close()
    finally:
        frontend_proc.terminate()
        backend_proc.terminate()
        try:
            frontend_proc.wait(timeout=5)
            backend_proc.wait(timeout=5)
        except Exception:
            frontend_proc.kill()
            backend_proc.kill()


if __name__ == "__main__":
    main()
