"""Exercise the public build on desktop and mobile, without external services."""

import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from playwright.sync_api import sync_playwright


def exercise(page, width):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.set_default_timeout(12000)
    page.goto(f"http://127.0.0.1:{http.server_port}/", wait_until="networkidle")
    page.locator("#result").filter(has_text="ارسم").wait_for()
    page.click("#mode-practice")
    assert page.inner_text("#model-letter")
    page.click("#next")
    page.click("#mode-free")
    assert page.is_hidden("#target")
    pad = page.locator("#pad")
    pad.scroll_into_view_if_needed()
    b = pad.bounding_box()
    x = b["x"] + b["width"] / 2
    y = b["y"] + b["height"] / 4
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 4, y + b["height"] / 2, steps=10)
    page.mouse.up()
    page.locator(".guess").wait_for()
    assert "٪" in page.inner_text("#result")
    assert page.locator("#grid button").count() == 28
    page.locator("#grid button").nth(2).click()
    assert "١٢٠" in page.inner_text("#breakdown")
    assert "تاء" in page.inner_text("#breakdown")
    assert page.locator("#grid button").nth(2).get_attribute("aria-pressed") == "true"
    # The fonts and photos are served by the site itself.
    assert page.evaluate("document.fonts.check('700 40px Ruqaa')")
    assert page.evaluate("[...document.images].every((i) => i.complete && i.naturalWidth > 0)")
    assert page.evaluate("document.documentElement.scrollWidth") <= width
    assert not errors, errors


if __name__ == "__main__":
    handler = partial(SimpleHTTPRequestHandler, directory="_site")
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as http:
        Thread(target=http.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(channel=os.getenv("BROWSER_CHANNEL") or None)
                for size in [(390, 844), (1280, 900)]:
                    tab = browser.new_page(
                        viewport=dict(zip(("width", "height"), size, strict=True))
                    )
                    exercise(tab, size[0])
                    print("Passed", size)
                    tab.close()
                browser.close()
        finally:
            http.shutdown()
