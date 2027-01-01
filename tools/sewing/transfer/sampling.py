"""Run the print shader against dense CPU quadrature in an offline page."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import launch_args, root, url


def check(args):
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        script = Path(tmp) / "sampling.js"
        subprocess.run(
            [
                root / "node_modules/.bin/rolldown",
                Path(__file__).with_suffix(".ts"),
                "-f",
                "es",
                "-o",
                script,
            ],
            cwd=root,
            check=True,
        )
        browser = pw.chromium.launch(executable_path=args.chromium, args=launch_args(args))
        page = browser.new_page()

        def route(request):
            if request.request.url == url + "/":
                request.fulfill(
                    body='<script type="module" src="/sampling.js"></script>',
                    content_type="text/html",
                )
            elif request.request.url == url + "/sampling.js":
                request.fulfill(path=script, content_type="text/javascript")
            else:
                request.abort()

        page.route("**/*", route)
        page.goto(url)
        page.wait_for_function("!!window.measure")
        result = page.evaluate("() => window.measure()")
        browser.close()
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chromium")
    parser.add_argument("--swiftshader", action="store_true")
    print(json.dumps(check(parser.parse_args()), indent=2))
