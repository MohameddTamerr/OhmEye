"""Screenshot the app running his model, in a real browser."""

import os
import sys

from playwright.sync_api import sync_playwright

URL = os.environ.get("APP_URL", "http://127.0.0.1:8501")
OUT = "/downloads"


def shot(page, name):
    path = os.path.join(OUT, name)
    page.screenshot(path=path)
    print("wrote", path, os.path.getsize(path), "bytes")


def wait_text(page, text, timeout=90000):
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
        wait_text(page, "Board Radiology")
        page.wait_for_timeout(3000)

        page.get_by_role("button", name="Load the bundled example pair").click()
        wait_text(page, "FINDINGS")
        page.wait_for_timeout(6000)
        print("body has model line:", "called background" in page.inner_text("body"))

        page.set_viewport_size({"width": 1440, "height": 1500})
        page.wait_for_timeout(1500)
        shot(page, "ohmeye-01-model-run.png")

        page.set_viewport_size({"width": 1440, "height": 1000})
        page.wait_for_timeout(800)
        page.get_by_role("button", name="F13").first.click()
        wait_text(page, "FINDING F")
        page.wait_for_timeout(3000)
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        page.wait_for_timeout(1500)
        page.set_viewport_size({"width": 1440, "height": 2600})
        page.wait_for_timeout(2000)
        shot(page, "ohmeye-02-magnified.png")

        # switch his model off: the app must fall back to the diff stage + rules
        page.set_viewport_size({"width": 1440, "height": 1000})
        page.wait_for_timeout(800)
        page.evaluate("window.scrollTo(0, 0)")
        page.get_by_text("Classify with his Random Forest").click()
        wait_text(page, "rules classifier")
        page.wait_for_timeout(5000)
        page.set_viewport_size({"width": 1440, "height": 1400})
        page.wait_for_timeout(1500)
        shot(page, "ohmeye-03-rules-fallback.png")
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
