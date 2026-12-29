"""Capture real Flask UI screenshots with Playwright (server must be running)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"


def main(url: str):
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1024}, device_scale_factor=1)
        page.goto(url, wait_until="networkidle", timeout=120000)
        page.wait_for_selector("#result-content:not([hidden])", timeout=120000)
        page.wait_for_timeout(1200)
        page.screenshot(path=str(OUT / "app_main.png"), full_page=True)
        print("saved", OUT / "app_main.png", page.viewport_size)
        # second example: finance news
        initial_label = page.locator("#pred-label").inner_text()
        page.locator(".chip").nth(1).click()
        page.wait_for_function(
            f"document.getElementById('pred-label').textContent !== {json.dumps(initial_label, ensure_ascii=False)}",
            timeout=120000,
        )
        page.wait_for_selector("#loading", state="hidden", timeout=120000)
        page.wait_for_timeout(800)
        page.screenshot(path=str(OUT / "app_finance.png"), full_page=True)
        print("saved", OUT / "app_finance.png")
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    args = parser.parse_args()
    main(args.url)
