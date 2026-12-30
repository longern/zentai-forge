"""Batch the actual WebGPU pipeline on a local-only Chromium page.
Run from a checkout after npm ci. Requires Playwright and Chromium.
"""

import argparse
import base64
import json
import subprocess
import tempfile
from pathlib import Path
from time import monotonic

from playwright.sync_api import sync_playwright
import receipts

root = Path(__file__).resolve().parents[2]
url = "http://localhost:23741"
cases = json.loads(Path(__file__).with_name("cases.json").read_text())


def launch_args(args):
    return (
        []
        if not args.swiftshader
        else [
            "--enable-unsafe-webgpu",
            "--enable-unsafe-swiftshader",
            "--use-angle=swiftshader",
            "--enable-features=Vulkan",
            "--use-vulkan=swiftshader",
            "--disable-dev-shm-usage",
        ]
    )


def run_trial(page, options):
    # A uniform mesh exports tens of MB. Avoid copying the entire text
    # repeatedly through the browser automation transport. Wrap the value
    # as an object so evaluate_handle retains the large string in JS.
    result = page.evaluate_handle("async opts=>({text:await window.run(opts)})", options)
    try:
        size = result.evaluate("r=>r.text.length")
        parts = []
        i = 0
        while i < size:
            s = result.evaluate(
                """(r,i)=>{
              let j=Math.min(i+524288,r.text.length)
              const tail=r.text.charCodeAt(j-1)
              if(tail>=0xd800 && tail<=0xdbff && j<r.text.length) j++
              return {end:j,part:r.text.slice(i,j)}
            }""",
                i,
            )
            if not i < s["end"] <= size:
                raise ValueError("truncated browser output")
            parts.append(s["part"])
            i = s["end"]
        return json.loads("".join(parts))
    finally:
        result.dispose()


def benchmark(args):
    args.out.mkdir(exist_ok=True, parents=True)
    refine = getattr(args, "refinement", None)
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as w:
        script = Path(temp) / "bundle.js"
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
        browser = w.chromium.launch(executable_path=args.chromium, args=launch_args(args))
        page = browser.new_page()
        page.on("pageerror", lambda v: print("Browser error", v, flush=True))
        page.on("console", lambda v: print(v.text[:300], flush=True))

        def route(request):
            path = request.request.url
            if path == url + "/garment.bin":
                request.fulfill(path=root / "public/garment.bin")
            elif path == url + "/block":
                request.fulfill(path=args.block)
            elif refine and path == url + "/coarse":
                request.fulfill(path=refine[0])
            elif path == url + "/index.js":
                request.fulfill(path=script, content_type="text/javascript")
            elif path == url + "/":
                request.fulfill(
                    body='<script type="module" src="/index.js"></script>', content_type="text/html"
                )
            else:
                request.abort()

        page.route("**/*", route)
        page.goto(url)
        page.wait_for_function("!!window.run", timeout=20000)
        info = page.evaluate(
            "async()=>{const a=await navigator.gpu.requestAdapter();return [a.info.vendor,a.info.architecture,a.info.description]}"
        )
        print("Adapter", info, flush=True)
        if refine:
            import numpy as np

            if len(refine) < 2:
                raise ValueError("supply coarse block and each subdivision directory")
            ends = []
            for directory in refine[1:]:
                with np.load(directory / "correspondence.npz", allow_pickle=False) as m:
                    ends.extend(m["paperEdges"].ravel().tolist())
            page.evaluate("edges=>window.refinement(edges)", ends)
            print("Prolonged initial open edges", len(ends) // 2, flush=True)
        stamp = receipts.context(args, script, browser.version, info, root / "public/garment.bin")
        selected = json.loads(args.config.read_text()) if args.config else cases
        failures = []
        for name, config in selected.items():
            options = dict(config)
            if not name.isalnum():
                raise ValueError(name)
            record = receipts.inputs(stamp, name, config, args.retest, args.revise)
            if receipts.reusable(args.out, record):
                print("Reusing verified batch files", name, flush=True)
                continue
            before = monotonic()
            print(name, flush=True)
            try:
                seed = args.retest or args.revise
                if seed:
                    prior = json.loads((seed / (name + ".trial.json")).read_text())
                    if prior["report"]["mode"] != options.get("mode", "balanced"):
                        raise ValueError("grade and retest modes must match")
                    if not options.get("full"):
                        raise ValueError("a retest requires a full audit file")
                    options["fixed"] = prior["paper"]["xy"]
                    if args.revise:
                        if prior["report"]["backingKPaPerMm"] or prior["report"][
                            "fabric"
                        ] != options.get("fabric", "CL02"):
                            raise ValueError("revisions start from contact-only on the same fabric")
                        options["rework"] = prior["closed"]["xyz"]
                output = run_trial(page, options)
                summary = output["summary"]
                if seed:
                    if prior["report"]["template"] != summary["report"]["template"]:
                        raise ValueError("retest changed template")
                    if prior["contact"] != output["review"]["contact"]:
                        raise ValueError("retest changed body or registration")
                    if summary["measurementsCm"] != prior["measurementsCm"]:
                        raise ValueError("retest changed the body")
                    if (
                        args.retest
                        and "review" in output
                        and output["review"]["paper"] != prior["paper"]
                    ):
                        raise ValueError("retest modified the paper")
                    if args.revise:
                        contact = output["contact"]
                        contact["summary"]["adapter"] = info
                        if contact["review"]["paper"] != output["review"]["paper"]:
                            raise ValueError("refitted pair has mismatched paper")
                        out = args.out / "contact"
                        out.mkdir(exist_ok=True)
                        for suffix, key in (("trial", "review"), ("summary", "summary")):
                            (out / (name + "." + suffix + ".json")).write_text(
                                json.dumps(contact[key], ensure_ascii=False, separators=(",", ":"))
                            )
                        (out / (name + ".glb")).write_bytes(base64.b64decode(contact["glb"]))
                        print(summary["report"]["adjustment"], flush=True)
                summary["adapter"] = info
                for suffix, key in [("summary", "summary"), ("trial", "review"), ("plate", "plate")]:
                    if key in output:
                        (args.out / (name + "." + suffix + ".json")).write_text(
                            json.dumps(output[key], ensure_ascii=False, separators=(",", ":"))
                        )
                if "glb" in output:
                    (args.out / (name + ".glb")).write_bytes(base64.b64decode(output["glb"]))
                receipts.save(args.out, record)
                r = summary["report"]
                print(
                    name,
                    r["digitalPass"],
                    r["failures"],
                    r["closed"]["peak"],
                    r["seams"]["gapMax"],
                    round(monotonic() - before, 1),
                    flush=True,
                )
            except Exception as e:
                print(str(e), flush=True)
                failures.append(name)
        browser.close()
        if failures:
            raise RuntimeError("could not complete " + str(failures))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--config", type=Path)
    reuse = p.add_mutually_exclusive_group()
    reuse.add_argument(
        "--retest", type=Path, help="keep the exact net from each same-named prior .trial.json"
    )
    reuse.add_argument(
        "--revise",
        type=Path,
        help="start from the contact-only .trial.json and verify both conditions",
    )
    p.add_argument("--block", type=Path, default=root / "public/cuts/ZF-Atlas-6.zfsew")
    p.add_argument("--chromium")
    p.add_argument(
        "--refinement",
        type=Path,
        nargs="+",
        help="base.zfsew and subdivision directories, coarsest first",
    )
    p.add_argument("--swiftshader", action="store_true", help="use local Chromium software WebGPU")
    benchmark(p.parse_args())
