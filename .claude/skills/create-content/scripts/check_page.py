# /// script
# requires-python = ">=3.12"
# dependencies = ["playwright"]
# ///
"""Open a built notebook in headless Chromium, push its controls, report errors.

    uv run --script check_page.py site/<subject>/<name>.html <screenshot-dir>

Exits 1 if Python never starts, a cell fails, or the page has an uncaught JavaScript
error. A published page shows no traceback: the output of a failed cell just disappears,
so that is what this script looks for.
"""

import functools
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import TimeoutError as NotReady
from playwright.sync_api import sync_playwright

START_TIMEOUT = 90  # seconds; loading Pyodide usually takes about 30
BUDGET = 40  # seconds spent on controls
TILE = 1200  # screenshot height

# The page first shows a dead, pre-rendered copy. It is live once that copy is replaced.
MARK_PRERENDER = "document.querySelectorAll('.output-area').forEach(e => e.dataset.dead = 1)"
IS_LIVE = """() => !document.body.innerText.includes('Loading…')
    && !document.querySelector('.output-area[data-dead]')
    && document.querySelector('.output-area')"""
BUSY = "[data-testid=loading-indicator]"  # shown exactly while cells run
OUTPUTS = """() => Object.fromEntries([...document.querySelectorAll('.output-area')]
    .filter(e => e.innerHTML.trim())
    .map(e => [e.getAttribute('cellid'), e.innerText.trim().slice(0, 80) || e.innerHTML.slice(0, 160)]))"""
BOTTOM = """() => Math.max(...[...document.querySelectorAll('.output-area')]
    .map(e => e.getBoundingClientRect().bottom))"""


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def settle(page, quiet=0.4, limit=30):
    """Wait until Python has been idle for `quiet` seconds."""
    idle, start = time.time(), time.time()
    while time.time() - idle < quiet:
        if time.time() - start > limit:
            raise NotReady(f"Python still busy after {limit}s")
        if page.locator(BUSY).count():
            idle = time.time()
        page.wait_for_timeout(30)


class Checker:
    def __init__(self, page, shots):
        self.page, self.shots = page, shots
        self.problems, self.expected, self.broken = [], {}, set()
        self.tried, self.skipped = 0, 0
        page.on("pageerror", lambda e: self.problems.append(f"JavaScript: {e}"))

    def check(self, when):
        now = self.page.evaluate(OUTPUTS)
        for cell in self.expected.keys() - now.keys() - self.broken:
            self.broken.add(cell)
            self.problems.append(f"{when}: this output disappeared: {self.expected[cell]!r}")

    def shoot(self, name):
        bottom = min(self.page.evaluate(BOTTOM), self.page.viewport_size["height"])
        for n, y in enumerate(range(0, int(bottom), TILE), 1):
            clip = {"x": 0, "y": y, "width": 1100, "height": min(TILE, bottom - y + 20)}
            self.page.screenshot(path=self.shots / f"{name}-{n}.png", clip=clip)

    def push(self, scope, where):
        """Move every visible slider to both ends, and click every visible widget button."""
        targets = [
            (f"{scope} [role=slider]", ("End", "Home", "ArrowRight"), "slider"),
            (f"{scope} marimo-anywidget button", ("Enter",), "widget button"),
        ]
        for selector, keys, kind in targets:
            items = self.page.locator(selector)
            for i in range(items.count()):
                if time.time() > self.deadline:
                    self.skipped += 1
                    continue
                item = items.nth(i)
                if not item.is_visible() or not item.is_enabled():
                    continue
                for key in keys:
                    item.press(key, timeout=5000)
                    settle(self.page)
                    self.check(f"{where}, {kind} {i + 1}, key {key}")
                self.tried += 1

    def run(self, url):
        page = self.page
        page.goto(url)
        page.wait_for_selector(".output-area", state="attached")
        self.expected = page.evaluate(OUTPUTS)
        page.evaluate(MARK_PRERENDER)
        page.wait_for_function(IS_LIVE, timeout=START_TIMEOUT * 1000)
        settle(page, quiet=1.5, limit=60)
        self.check("on load")
        self.expected |= page.evaluate(OUTPUTS)
        self.shoot("start")
        self.deadline = time.time() + BUDGET
        self.push(".output-area", "lesson")
        self.shoot("end")
        folds = page.locator(".output-area button[aria-expanded]")
        for i in range(folds.count()):
            if folds.nth(i).get_attribute("aria-expanded") == "false":
                folds.nth(i).click()
                settle(page)
            self.check(f"opening fold {i + 1}")
            self.shoot(f"fold{i + 1}")
            self.push("marimo-accordion", f"fold {i + 1}")


def main():
    html, shots = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    shots.mkdir(parents=True, exist_ok=True)
    handler = functools.partial(QuietHandler, directory=str(html.parent))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    with sync_playwright() as p:
        browser = p.chromium.launch()
        # Tall, because marimo scrolls inside the page: screenshots miss what is off screen.
        page = browser.new_page(viewport={"width": 1100, "height": 9000})
        checker = Checker(page, shots)
        try:
            checker.run(f"http://127.0.0.1:{server.server_port}/{html.name}")
        except NotReady as error:
            checker.problems.append(str(error))
        browser.close()

    print(f"Pushed {checker.tried} sliders and widget buttons. Screenshots: {shots}")
    if checker.skipped:
        print(f"Out of time: {checker.skipped} controls not pushed.")
    print("Never pushed: dropdowns, switches, text boxes, dragging inside custom widgets.")
    if checker.problems:
        sys.exit("FAIL\n" + "\n".join(checker.problems))
    print("ok")


if __name__ == "__main__":
    main()
