"""Drive the running Streamlit app with a real browser and capture screenshots."""

import os
import sys

from playwright.sync_api import sync_playwright

URL = os.environ.get("APP_URL", "http://127.0.0.1:8501")
ROOT = "/downloads/pcb-inspector"
OUT = "/downloads"


def shot(page, name):
    path = os.path.join(OUT, name)
    page.screenshot(path=path)
    print("wrote", path, os.path.getsize(path), "bytes")


def wait_text(page, text, timeout=60000):
    page.wait_for_function("t => document.body.innerText.includes(t)", arg=text, timeout=timeout)


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        ctx = browser.new_context(viewport={"width": 1440, "height": 1000}, device_scale_factor=2)
        page = ctx.new_page()
        page.goto(URL, wait_until="domcontentloaded")
        wait_text(page, "Board Radiology", 90000)
        page.wait_for_timeout(4000)
        shot(page, "pcb-ui-01-upload.png")

        page.locator('input[type="file"]').nth(0).set_input_files(
            os.path.join(ROOT, "examples/golden.png"))
        page.wait_for_timeout(2500)
        page.locator('input[type="file"]').nth(1).set_input_files(
            os.path.join(ROOT, "examples/test.png"))
        wait_text(page, "FINDINGS")
        page.wait_for_timeout(2000)
        page.locator('input[type="file"]').nth(2).set_input_files(
            os.path.join(ROOT, "examples/ground_truth.json"))
        page.wait_for_timeout(2500)
        page.get_by_text("Score this run against ground truth").click()
        wait_text(page, "PRECISION")
        page.wait_for_timeout(5000)

        page.set_viewport_size({"width": 1440, "height": 2380})
        page.wait_for_timeout(2500)
        shot(page, "pcb-ui-02-report.png")

        page.set_viewport_size({"width": 1440, "height": 1000})
        page.wait_for_timeout(1200)
        page.get_by_role("button", name="F02").first.click()
        wait_text(page, "FINDING F")
        page.wait_for_timeout(3000)
        page.set_viewport_size({"width": 1440, "height": 2760})
        page.wait_for_timeout(2000)
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(2000)
        shot(page, "pcb-ui-03-magnified.png")

        browser.close()


if __name__ == "__main__":
    sys.exit(main())
