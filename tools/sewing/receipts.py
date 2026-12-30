"""Content checks for resuming a long batch after a process interruption.

These are local consistency records, not signatures or physical evidence.
A failed screen is still a complete export. Never consume partial output
and always recheck the coordinates independently in the audit stage.
"""

from hashlib import sha256
import json
import os
from pathlib import Path


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def context(args, script, version, info, body):
    chain = getattr(args, "refinement", None)
    return dict(
        bundle=digest(script),
        harness=digest(Path(__file__).with_name("benchmark.py")),
        body=digest(body),
        material=digest(args.block),
        chromium=version,
        adapter=info,
        swiftshader=bool(args.swiftshader),
        parent=digest(chain[0]) if chain else None,
        lineage=[digest(d / "correspondence.npz") for d in chain[1:]] if chain else [],
    )


def inputs(context, key, options, retest=None, revise=None):
    seed = retest or revise
    return dict(
        **context,
        name=key,
        case=options,
        step="revise" if revise else "retest" if retest else "trial",
        seed=digest(seed / (key + ".trial.json")) if seed else None,
    )


def paths(record):
    name = record["name"]
    if not name.isalnum():
        raise ValueError("invalid receipt id")
    suffix = ["summary.json"]
    if record["case"].get("full"):
        suffix.extend(["trial.json", "glb"])
    if record["case"].get("plate"):
        suffix.append("plate.json")
    names = [name + "." + v for v in suffix]
    if record["step"] == "revise":
        names.extend("contact/" + name + "." + v for v in ("summary.json", "trial.json", "glb"))
    return names


def snapshot(folder, record):
    return dict(inputs=record, files={p: digest(folder / p) for p in paths(record)})


def save(folder, record):
    target = folder / (record["name"] + ".receipt.json")
    tmp = target.with_suffix(".part")
    tmp.write_text(
        json.dumps(snapshot(folder, record), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    tmp.replace(target)


def reusable(folder, record):
    if os.getenv("ZF_RESUME") != "1":
        return False
    target = folder / (record["name"] + ".receipt.json")
    try:
        prior = json.loads(target.read_text())
        return (
            isinstance(prior, dict)
            and prior.get("inputs") == record
            and prior == snapshot(folder, record)
        )
    except (OSError, ValueError):
        return False
