"""Check the built mobile measurement flow locally with Playwright and Pillow."""

import argparse
import json
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright

site = "http://localhost:23741/"
dist = Path(__file__).resolve().parents[1] / "dist"


def visible_body(page):
    # A tape or a successful WebGL draw alone does not mean a body is visible.
    # Compare the composited pixels with and without just the canvas. Leave
    # the labels, tape, background, buttons and viewport exactly as they are.
    diagram = page.locator(".measure-diagram")
    diagram.locator("canvas[data-renderer]").wait_for()
    page.wait_for_function(
        """() => {
          const box = document.querySelector('.measure-diagram canvas')
          return box && box.width === box.clientWidth && box.height === box.clientHeight &&
            document.getAnimations().every(a => a.playState !== 'running')
        }"""
    )
    page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
    image = Image.open(BytesIO(diagram.screenshot())).convert("RGB")
    hidden = diagram.screenshot(style=".measure-diagram canvas { opacity: 0 !important }")
    diff = ImageChops.difference(image, Image.open(BytesIO(hidden)).convert("RGB"))
    area = sum(diff.convert("L").histogram()[8:]) / (image.width * image.height)
    assert area > 0.04, f"Body missing from {page.viewport_size}, visible area {area:.2%}"


def check(page):
    # Serve only the local build. No live site, account or real user data.
    files = {"/" + p.relative_to(dist).as_posix(): p for p in dist.rglob("*") if p.is_file()}
    files["/"] = files["/index.html"]

    def serve(route):
        url = route.request.url
        path = files.get(urlsplit(url).path)
        if url.startswith(site) and path:
            route.fulfill(path=path)
        else:
            route.abort()

    page.route("**/*", serve)
    errors = []
    page.on("pageerror", lambda error: errors.append(error))
    values = {"height": 174, "chest": 94, "waist": 81, "hip": 99}
    page.add_init_script(
        "if (!sessionStorage.seeded) {"
        f"localStorage.setItem('zf-measures-v2', JSON.stringify({json.dumps(values)}));"
        "sessionStorage.seeded = 'yes' }"
    )

    def click(label):
        page.get_by_role("button", name=label, exact=True).click()

    page.goto(site)
    page.locator(".viewport.ready").wait_for()
    click("已填 4")
    assert page.locator(".measure-row").count() == len(values)
    click("腰围，已填写81 cm")
    visible_body(page)
    click("下一项")
    assert page.locator(".measure-editor h2").inner_text() == "臀围"
    page.set_viewport_size({"width": 844, "height": 390})
    visible_body(page)
    page.set_viewport_size({"width": 390, "height": 750})
    click("取消")
    with page.expect_download() as save:
        click("确认并下载标准 GLB")
    with save.value.path().open("rb") as model:
        assert model.read(4) == b"glTF"
    page.locator(".design-file").wait_for()
    page.reload()
    page.locator(".design-file").wait_for()
    saved = page.evaluate("JSON.parse(localStorage.getItem('zf-measures-v2'))")
    assert saved == dict(values, confirmed=True)
    click("返回身体尺寸")
    click("已填 4")
    assert page.locator(".measure-row").count() == len(values)
    assert not errors, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", choices=["chromium", "webkit"], default="chromium")
    parser.add_argument("--executable", type=Path)
    args = parser.parse_args()
    with sync_playwright() as playwright:
        engine = getattr(playwright, args.browser)
        browser = engine.launch(executable_path=args.executable)
        try:
            page = browser.new_page(
                viewport={"width": 390, "height": 750}, is_mobile=True, has_touch=True
            )
            page.set_default_timeout(90000)
            check(page)
            print(args.browser, browser.version, "mobile measurements and download passed")
        finally:
            browser.close()
