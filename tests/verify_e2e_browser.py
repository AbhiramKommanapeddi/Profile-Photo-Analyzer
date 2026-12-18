"""End-to-end Playwright browser verification against live FastAPI + Vite dev servers."""

from pathlib import Path
import os
import subprocess
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright

ARTIFACT_DIR = Path(
    r"C:\Users\abhik\.gemini\antigravity\brain\b5d2dd47-d930-4988-a590-9eb5ebc47b6d"
)

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def wait_for_url(url: str, proc: subprocess.Popen, timeout: float = 35.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Process for {url} exited early ({proc.returncode})")
        try:
            with _NO_PROXY_OPENER.open(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for {url}")


def main() -> None:
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    os.environ["no_proxy"] = "127.0.0.1,localhost"
    backend_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"],
    )
    frontend_proc = subprocess.Popen(
        ["npm.cmd", "run", "dev", "--", "--host", "127.0.0.1", "--port", "5173"],
        cwd="frontend",
    )

    try:
        wait_for_url("http://127.0.0.1:8000/api/health", backend_proc)
        wait_for_url("http://127.0.0.1:5173", frontend_proc)

        errors = []
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.on("pageerror", lambda err: errors.append(f"PAGEERROR: {err}"))
            page.on(
                "console",
                lambda msg: errors.append(f"CONSOLE_ERR: {msg.text}")
                if msg.type == "error"
                else None,
            )

            # 1. Single Photo Flow
            page.goto("http://127.0.0.1:5173", wait_until="networkidle")
            page.locator("input[type='file']").set_input_files(
                str(Path("sample_photos/photo_1_lead_outdoor.jpg").resolve())
            )
            page.wait_for_selector(".verdict-title", timeout=20000)
            verdict_text = page.locator(".verdict-title").inner_text()
            score_text = page.locator(".score-big").inner_text()
            print(f"Single Photo UI Verdict: {verdict_text} | Score: {score_text}")
            page.screenshot(path=str(ARTIFACT_DIR / "ui_single_photo.png"), full_page=True)

            # Open Audit drawer to verify it renders cleanly
            page.get_by_text("CV + Rule Reconciliation Audit").click()
            page.wait_for_selector(".audit-table", timeout=5000)

            # 2. Bonus 3-Photo Lineup Flow
            page.get_by_role("button", name="3-Photo Lineup").click()
            file_inputs = page.locator("input[type='file']")
            assert file_inputs.count() == 3
            file_inputs.nth(0).set_input_files(
                str(Path("sample_photos/photo_3_sunglasses_backlit.jpg").resolve())
            )
            file_inputs.nth(1).set_input_files(
                str(Path("sample_photos/photo_1_lead_outdoor.jpg").resolve())
            )
            file_inputs.nth(2).set_input_files(
                str(Path("sample_photos/photo_2_serious_indoor.jpg").resolve())
            )
            page.get_by_role("button", name="Rank 3/3 Photos by Likeability").click()
            page.wait_for_selector(".ranked-cards", timeout=25000)
            cards = page.locator(".rank-card")
            assert cards.count() == 3
            first_banner = cards.nth(0).locator(".rank-banner").inner_text()
            print("Lineup #1 Banner:", first_banner.replace("\n", " "))
            page.screenshot(path=str(ARTIFACT_DIR / "ui_lineup_ranker.png"), full_page=True)

            browser.close()

        if errors:
            raise RuntimeError("Browser errors detected:\n" + "\n".join(errors))
        print("E2E Browser Verification PASSED with 0 console/page errors!")
    finally:
        frontend_proc.terminate()
        backend_proc.terminate()
        frontend_proc.wait(timeout=5)
        backend_proc.wait(timeout=5)


if __name__ == "__main__":
    main()
