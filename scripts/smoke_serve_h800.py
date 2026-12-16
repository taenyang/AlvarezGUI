"""Smoke-test a registered model on real H800 cards, through the launcher's own code paths.

Builds the pod work directory exactly as H800Launcher.start_serving does (same SGLANG_POD_SCRIPT /
SERVE_POD_SCRIPT, same spec.json, same deployment_manifest), applies it, waits for the adapter to
answer, runs one real inference, then tears the Deployment down.

    .venv/bin/python scripts/smoke_serve_h800.py --version minicpm-v-4.7-35b-a3b --image <png>
"""
from __future__ import annotations

import argparse
import json
import secrets
import shutil
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from alvarezgui.h800_launcher import (  # noqa: E402
    CFS_ROOT,
    H800_KUBECONFIG,
    H800_TEMPLATE,
    SERVE_POD_SCRIPT,
    SGLANG_POD_SCRIPT,
    deployment_manifest,
    rollout_probes,
    sglang_servable,
    tensor_parallel_size,
)
from alvarezgui.node_agent.android_tasks import SHOPPING_INSTRUCTION  # noqa: E402


def kube(kubeconfig: str, *args: str, stdin: str | None = None) -> str:
    import subprocess

    result = subprocess.run(["kubectl", "--kubeconfig", kubeconfig, *args],
                            capture_output=True, text=True, input=stdin, timeout=600)
    if result.returncode:
        raise RuntimeError(f"kubectl {' '.join(args[:3])}: {result.stderr.strip()[-600:]}")
    return result.stdout


def main(args: argparse.Namespace) -> int:
    root = Path(args.root)
    model = root / "alvarez-models" / args.model_dir
    if not (model / "config.json").is_file():
        raise SystemExit(f"{model} has no config.json")
    backend = "sglang" if sglang_servable(model) else "hf"
    cards = tensor_parallel_size(model)
    name = f"alvarez-smoke-{args.tag}"
    # Never under alvarez-serving/: the running launcher scans that root, finds a directory with a
    # spec.json and no trials behind it, and deletes the Deployment out from under this script.
    work = Path(args.work_root or (root / "alvarez-probe" / "serve-smoke")) / args.tag
    if work.exists():
        shutil.rmtree(work)
    (work / "src").mkdir(parents=True)
    shutil.copytree(Path(__file__).resolve().parent.parent / "src" / "alvarezgui",
                    work / "src" / "alvarezgui", ignore=shutil.ignore_patterns("__pycache__"))
    token = work / "token"
    token.touch(mode=0o600)
    token.write_text(secrets.token_urlsafe(32))
    script = SGLANG_POD_SCRIPT if backend == "sglang" else SERVE_POD_SCRIPT
    (work / "pod.sh").write_text(script.format(work=work, root=root, src=work / "src"))
    spec = {"eval_id": name, "index": 0, "model_version": args.version,
            "models": {args.version: {"path": str(model), "backend": backend}},
            "sglang_memory": 0.8, "sglang_args": ["--enable-deterministic-inference"]}
    if cards != 1:
        spec["cards"] = cards
        if backend == "sglang":
            spec["sglang_args"] = [*spec["sglang_args"], "--tp-size", str(cards)]
    (work / "spec.json").write_text(json.dumps(spec, indent=2))

    print(f"model={model}\nbackend={backend} cards={cards} sglang_args={spec.get('sglang_args')}")
    manifest = deployment_manifest(json.loads(kube(args.kubeconfig, "get", "deployment", args.template, "-o", "json")),
                                   name, name, work / "pod.sh", rollout_probes(work), cards=cards)
    limits = manifest["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"]
    print("pod gpu limits:", json.dumps(limits, sort_keys=True))
    kube(args.kubeconfig, "apply", "-f", "-", stdin=json.dumps(manifest))
    print(f"applied deployment {name}; waiting up to {args.timeout}s for the adapter")

    deadline = time.monotonic() + args.timeout
    endpoint = None
    try:
        while time.monotonic() < deadline:
            if (work / "FAILED").exists():
                print("POD FAILED:\n" + (work / "FAILED").read_text()[-3000:])
                return 1
            ready = work / "ready.json"
            if ready.exists():
                pods = json.loads(kube(args.kubeconfig, "get", "pods", "-l", f"gpu-be-label={name}", "-o", "json"))
                ips = [p["status"].get("podIP") for p in pods["items"]
                       if p["status"].get("phase") == "Running" and not p["metadata"].get("deletionTimestamp")]
                if len(ips) == 1 and ips[0]:
                    endpoint = f"http://{ips[0]}:{json.loads(ready.read_text())['port']}"
                    break
            time.sleep(10)
        if endpoint is None:
            print("TIMED OUT. last 3000 chars of run.log:")
            log = work / "run.log"
            print(log.read_text()[-3000:] if log.exists() else "(no run.log)")
            return 1
        bearer = {"Authorization": f"Bearer {token.read_text().strip()}"}
        started = time.monotonic()
        with urlopen(Request(f"{endpoint}/health", headers=bearer), timeout=30) as response:
            print(f"health {response.status} after {time.monotonic() - started:.0f}s at {endpoint}")
        body = json.dumps({
            "request_id": "smoke", "model_version": args.version, "instruction": args.instruction,
            "image_uri": Path(args.image).resolve().as_uri(), "temperature": 0, "timeout_ms": 180000,
        }).encode()
        started = time.monotonic()
        request = Request(f"{endpoint}/internal/v1/model/infer", data=body,
                          headers={**bearer, "Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=300) as response:
                payload = json.loads(response.read())
        except HTTPError as error:
            # 422 is the service rejecting the model's text, not a serving failure: show what it said.
            detail = error.read().decode(errors="replace")[:600]
            print(f"infer {time.monotonic() - started:.1f}s -> HTTP {error.code}: {detail}")
            return 1
        print(f"infer {time.monotonic() - started:.1f}s -> {json.dumps(payload, ensure_ascii=False)[:600]}")
        return 0
    finally:
        if not args.keep:
            kube(args.kubeconfig, "delete", "deployment", name, "--ignore-not-found", "--wait=false")
            print(f"deleted deployment {name} (work dir kept at {work})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="registered model version, used as the serving key")
    parser.add_argument("--model-dir", help="directory under alvarez-models (defaults to --version)")
    parser.add_argument("--image", required=True)
    parser.add_argument("--instruction", default=SHOPPING_INSTRUCTION,
                        help="default is the shopping fixture prompt: the endpoint rejects "
                             "anything that is not a single JSON action with 422")
    parser.add_argument("--root", default=str(CFS_ROOT))
    parser.add_argument("--work-root", help="pod work directory root; must stay outside alvarez-serving/")
    parser.add_argument("--kubeconfig", default=H800_KUBECONFIG)
    parser.add_argument("--template", default=H800_TEMPLATE)
    parser.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--keep", action="store_true")
    arguments = parser.parse_args()
    arguments.model_dir = arguments.model_dir or arguments.version
    raise SystemExit(main(arguments))
