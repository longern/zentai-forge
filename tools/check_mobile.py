"""Check the built mobile measurement flow locally with Playwright and Pillow."""

import argparse
import json
import struct
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageChops, ImageDraw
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


def check_turntable(page):
    # Check rendered pixels as well as the projected height. Merely removing
    # rotation, or freezing the measuring tape, must fail this regression.
    stage = page.locator(".viewport")
    canvas = stage.locator("canvas[data-renderer]")
    box = canvas.bounding_box()
    row = page.locator(".measure-scroll").bounding_box()
    inline = page.locator(".measure-editor.inline").bounding_box()
    assert box["width"] >= page.viewport_size["width"] * 0.45
    assert box["x"] + box["width"] <= row["x"]
    assert box["y"] + box["height"] <= inline["y"]
    assert row["y"] + row["height"] <= inline["y"]
    assert inline["width"] == page.viewport_size["width"]
    page.wait_for_timeout(500)
    x, y = box["x"] + box["width"] / 2 - 72, box["y"] + box["height"] * 0.5
    heights, widths, projected = [], [], []
    for i in range(5):
        if i:
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x + 143, y + 4, steps=4)
            page.mouse.up()
        page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
        projected.append(
            stage.evaluate("e => parseFloat(e.style.getPropertyValue('--floor-width'))")
        )
        image = Image.open(BytesIO(stage.screenshot())).convert("RGB")
        hidden = stage.screenshot(style=".viewport canvas { opacity: 0 !important }")
        diff = ImageChops.difference(image, Image.open(BytesIO(hidden)).convert("RGB"))
        bounds = diff.convert("L").point(lambda n: 255 if n > 48 else 0).getbbox()
        assert bounds, f"Missing body after {i} turns"
        left, top, right, bottom = bounds
        assert 0 < left < right < image.width and 0 < top < bottom < image.height, bounds
        heights.append(bottom - top)
        widths.append(right - left)
    assert max(widths) > 2 * min(widths), f"Model did not rotate: {widths}"
    # A tilted view can show slightly more of the heels at different angles.
    assert max(heights) - min(heights) < 0.035 * max(heights), heights
    assert max(projected) - min(projected) < 0.05, projected
    print("Full rotation, rendered body heights", heights, "widths", widths, flush=True)


def coloured_model(glb):
    # Simulate a texture tool. Replace the standard model's embedded
    # white PNG, preserving all mesh and UV bytes and their offsets.
    length, kind = struct.unpack_from("<I4s", glb, 12)
    assert kind == b"JSON"
    doc = json.loads(glb[20 : 20 + length])
    view = doc["bufferViews"][doc["images"][0]["bufferView"]]
    binary = glb[28 + length :]
    offset = view["byteOffset"]
    assert 0 <= len(binary) - (offset + view["byteLength"]) < 4
    texture = Image.new("RGB", (2400, 3200))
    draw = ImageDraw.Draw(texture)
    for row in range(8):
        for column in range(6):
            x, y = column * 400, row * 400
            draw.rectangle((x, y, x + 399, y + 399), (32 * column + 40, 25 * row + 30, 160))
    image = BytesIO()
    texture.save(image, "PNG")
    view["byteLength"] = image.tell()
    binary = binary[:offset] + image.getvalue()
    doc["buffers"][0]["byteLength"] = len(binary)
    data = json.dumps(doc).encode()
    data += b" " * (-len(data) % 4)
    binary += b"\0" * (-len(binary) % 4)
    header = struct.pack("<4sIII4s", b"glTF", 2, 28 + len(data) + len(binary), len(data), b"JSON")
    return header + data + struct.pack("<I4s", len(binary), b"BIN\0") + binary


def check_proof(page, model):
    def button(label):
        return page.get_by_role("button", name=label, exact=True)

    def ready(label):
        # Allow software WebGPU time for both cloth solves, including
        # any automatic revisions. Fail immediately on a visible problem.
        problem = page.locator(".fit-note.warn, .review [role=alert], .design-file [role=alert]")
        button(label).or_(problem).first.wait_for(timeout=4_200_000)
        assert not problem.count(), problem.first.inner_text()

    page.locator("input[type=file]").set_input_files(
        {"name": "Swatch.glb", "mimeType": "model/gltf-binary", "buffer": coloured_model(model)}
    )
    ready("检查缝合效果")
    assert not button("确认并保存校样").count()
    button("检查缝合效果").click()
    page.get_by_label("查看部位").select_option("feet")
    button("原设计").click()
    ready("查看缝合后")
    assert not button("确认并保存校样").count()
    button("缝合后").click()
    ready("确认并保存校样")
    assert not button("保存缝线和裁剪线").count()
    with page.expect_download() as save:
        button("确认并保存校样").click()
    with Image.open(save.value.path()) as proof:
        assert proof.size == (2400, 3200)
        assert len(proof.getchannel("R").getcolors()) > 4
    button("保存缝线和裁剪线").wait_for()
    button("保存试穿模型").wait_for()
    print("GLB import, automatic layout, proof review and download passed", flush=True)


def check_split_editor(page, values):
    def button(label):
        return page.get_by_role("button", name=label, exact=True)

    def check_selection(label, key):
        page.locator(f'.viewport [data-guide="{key}"]').wait_for(state="attached")
        assert page.locator(".inline h2").inner_text() == label
        assert active.inner_text().startswith(label)
        row, box = active.bounding_box(), column.bounding_box()
        assert row["y"] >= box["y"] - 1
        assert row["y"] + row["height"] <= box["y"] + box["height"] + 1

    column = page.locator(".measure-scroll")
    active = column.locator(".measure-row[aria-current=true]")
    button("全部 28").click()
    assert not page.locator("input[type=search]").count()
    column.evaluate("el => el.scrollTop = el.scrollHeight")
    check_selection("胸围", "chest")
    assert abs(active.bounding_box()["y"] - column.bounding_box()["y"]) < 1
    active.click()
    assert active.bounding_box()["y"] > column.bounding_box()["y"] + 1
    column.evaluate("el => el.scrollTop = el.scrollHeight")
    column.locator(".measure-row").last.click()
    column.evaluate("el => el.scrollTop = 0")
    check_selection("前脚掌围", "ball")

    # Search previews a tape, but cancelling restores the prior selection.
    button("搜索尺寸").click()
    field = page.get_by_role("searchbox", name="搜索尺寸")
    assert field.evaluate("el => el === document.activeElement")
    field.fill("腰")
    assert column.locator(".measure-row").count() == 2
    button("取消搜索").click()
    check_selection("前脚掌围", "ball")
    button("常用").click()
    button("搜索尺寸").click()
    field.fill("腰高")
    column.locator(".measure-row").click()
    check_selection("腰高", "waistHeight")
    assert button("全部 28").get_attribute("aria-pressed") == "true"
    # Finishing without changes must not convert an estimate into an input.
    button("完成").click()
    button("编辑腰高").click()
    check_selection("腰高", "waistHeight")
    button("常用").click()
    button("胸围，已填写94 cm").click()
    unit = page.get_by_label("尺寸单位", exact=True)
    unit.select_option("in")
    assert page.locator(".entry input").input_value() == "37"
    unit.select_option("cm")

    # Simulate a keyboard that covers the bottom of the layout viewport.
    page.locator(".entry input").fill("94.5")
    page.evaluate("""() => {
        Object.defineProperty(visualViewport, 'height', {value: 365, configurable: true})
        visualViewport.dispatchEvent(new Event('resize'))
    }""")
    try:
        page.locator(".app[data-keyboard]").wait_for()
        assert page.locator(".measure-filters").is_hidden()
        assert "94.5" in active.inner_text()
        done = button("完成").bounding_box()
        assert done["y"] + done["height"] <= 365
        assert page.evaluate("JSON.parse(localStorage.getItem('zf-measures-v2'))") == values
        button("完成").click()
    finally:
        page.evaluate("""() => {
            delete visualViewport.height
            visualViewport.dispatchEvent(new Event('resize'))
        }""")
    button("编辑胸围").wait_for()
    assert page.evaluate("JSON.parse(localStorage.getItem('zf-measures-v2'))") == dict(
        values, chest=94.5
    )
    button("编辑胸围").click()
    button("减小胸围").click()
    button("完成").click()
    button("编辑胸围").click()
    assert page.evaluate("JSON.parse(localStorage.getItem('zf-measures-v2'))") == values
    button("全屏预览").click()
    button("显示常用标注").click()
    assert page.locator(".viewport [data-guide]").count() == 4
    button("尺寸标注").click()
    assert not page.locator(".viewport [data-guide]").count()
    button("退出全屏").click()
    check_selection("胸围", "chest")
    print("Split selection, search, units, keyboard and draft persistence passed", flush=True)


def check_method_dialog(page, values):
    sheet = page.locator("dialog.modal-sheet")
    launch = page.locator(".inline button[aria-haspopup=dialog]")
    column = page.locator(".measure-scroll")

    def press(label):
        sheet.get_by_role("button", name=label, exact=True).click()

    def saved():
        return page.evaluate("JSON.parse(localStorage.getItem('zf-measures-v2'))")

    def background():
        return page.evaluate("""() => {
          const box = el => {
            const {x, y, width, height} = el.getBoundingClientRect()
            return [x, y, width, height]
          }
          const list = document.querySelector('.measure-scroll')
          return [box(document.querySelector('.app .viewport')), box(list), list.scrollTop,
                  document.querySelector('.inline input').value]
        }""")

    # Browse away from the sticky selection before opening the guide.
    page.get_by_role("button", name="全部 28", exact=True).click()
    column.evaluate("el => el.scrollTop = el.scrollHeight")
    before = background()
    assert before[2] > 0
    launch.tap()
    visible_body(page)
    assert sheet.evaluate("d => d.matches(':modal') && d.contains(document.activeElement)")
    launch.evaluate("el => el.focus()")
    assert sheet.evaluate("d => d.contains(document.activeElement)")
    assert background() == before
    press("增加腰围")
    press("下一项")
    sheet.get_by_role("heading", name="腰高", exact=True).wait_for()
    press("上一项")
    sheet.get_by_role("heading", name="腰围", exact=True).wait_for()
    assert sheet.locator("input").input_value() == "81.5"
    assert saved() == values and background() == before
    press("在全身模型上查看")
    sheet.locator(".viewport.ready").wait_for()
    page.keyboard.press("Escape")
    visible_body(page)
    assert sheet.locator("input").input_value() == "81.5"
    page.set_viewport_size({"width": 844, "height": 390})
    visible_body(page)
    page.set_viewport_size({"width": 390, "height": 750})
    visible_body(page)
    press("取消")
    sheet.wait_for(state="detached")
    assert background() == before and saved() == values
    assert launch.evaluate("el => el === document.activeElement")

    # A short pull should spring back. A deliberate pull cancels the draft.
    launch.tap()
    press("增加腰围")
    handle = sheet.locator(".sheet-pull")
    box = handle.bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    for distance in (18, 115):
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x, y + distance, steps=4)
        assert abs(handle.bounding_box()["y"] - box["y"] - distance) < 2
        page.wait_for_timeout(110)  # Release at rest, without flick velocity.
        page.mouse.up()
        if distance == 18:
            visible_body(page)
            assert abs(handle.bounding_box()["y"] - box["y"]) < 1
    sheet.wait_for(state="detached")
    assert background() == before and saved() == values

    page.emulate_media(reduced_motion="reduce")
    try:
        launch.tap()
        sheet.wait_for()
        page.touchscreen.tap(8, 8)
        sheet.wait_for(state="detached")
        assert background() == before
        launch.tap()
        press("增加腰围")
        press("下一项")
        sheet.get_by_role("heading", name="腰高", exact=True).wait_for()
        press("完成")
        sheet.wait_for(state="detached")
        assert saved() == dict(values, waist=81.5)
        page.locator('.measure-row[aria-current=true][aria-label^="腰高，"]').wait_for()
        launch.tap()
        press("上一项")
        press("减小腰围")
        press("完成")
        sheet.wait_for(state="detached")
        assert saved() == values
    finally:
        page.emulate_media(reduced_motion="no-preference")
    print("Native measurement sheet, rotation, dismissal and staged changes passed", flush=True)


def check(page, proof=False):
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

    # A dedicated worker can fetch its script outside the page's frame.
    # Intercept the entire isolated test context, including that worker.
    page.context.route("**/*", serve)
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
    check_turntable(page)
    assert page.locator(".measure-row").count() == 8
    check_split_editor(page, values)
    click("已填 4")
    assert page.locator(".measure-row").count() == len(values)
    click("腰围，已填写81 cm")
    assert page.locator(".measure-editor h2").inner_text() == "腰围"
    ruler = page.get_by_role("slider", name="滑动调整腰围")
    ruler.press("ArrowRight")
    assert page.locator(".entry input").input_value() == "81.5"
    assert page.get_by_role("button", name="确认并下载标准 GLB").is_disabled()
    assert page.evaluate("JSON.parse(localStorage.getItem('zf-measures-v2'))") == values
    click("取消")
    assert page.locator(".entry input").input_value() == "81"
    # Rotating mid-edit should carry the draft into the detail view.
    # Cancelling there also resets the inline value on return.
    ruler.press("ArrowRight")
    page.set_viewport_size({"width": 844, "height": 390})
    page.locator(".measure-diagram").wait_for()
    assert page.locator(".entry input").input_value() == "81.5"
    page.set_viewport_size({"width": 390, "height": 750})
    click("取消")
    page.locator(".measure-editor.inline").wait_for()
    assert page.locator(".entry input").input_value() == "81"
    assert page.evaluate("JSON.parse(localStorage.getItem('zf-measures-v2'))") == values
    check_method_dialog(page, values)
    # A fresh profile starts its first fitting worker after confirming the
    # download. The page may already be network-idle before the worker starts.
    # Wait for that script before navigating, or WebKit can abort its fetch.
    with page.expect_worker(), page.expect_download() as save:
        click("确认并下载标准 GLB")
    with save.value.path().open("rb") as model:
        assert model.read(4) == b"glTF"
    page.locator(".design-file").wait_for()
    workers = []
    if proof:
        check_proof(page, save.value.path().read_bytes())
        page.on("worker", lambda worker: workers.append(worker.url))
    page.reload()
    page.locator(".design-file").wait_for()
    if proof:
        page.wait_for_function(
            """() => !document.querySelector('.design-action').innerText.includes('可以先上传')"""
        )
        # The 2-D seam allowance may be recalculated on a cache hit.
        # A new 3-D solve or print job at this point is unexpected.
        assert all(
            Path(urlsplit(url).path).name.startswith("allowance.worker-") for url in workers
        ), f"Expected the same checked blank to be reused, found {workers}"
        assert not page.locator(".design-file [role=alert]").count()
        assert page.get_by_role("button", name="选择设计文件").is_visible()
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
    parser.add_argument("--proof", action="store_true", help="Also run the full WebGPU print flow")
    args = parser.parse_args()
    with sync_playwright() as playwright:
        engine = getattr(playwright, args.browser)
        browser = engine.launch(executable_path=args.executable)
        try:
            page = browser.new_page(
                viewport={"width": 390, "height": 750}, is_mobile=True, has_touch=True
            )
            page.set_default_timeout(90000)
            check(page, args.proof)
            print(args.browser, browser.version, "mobile measurements and download passed")
        finally:
            browser.close()
