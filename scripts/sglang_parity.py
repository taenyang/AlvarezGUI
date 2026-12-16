"""Compare two ``/internal/v1/model/infer`` endpoints on real screenshots.

Both sides speak the same protocol, so this checks the whole sglang adapter path against HF serving.
Run from the repo root with ``set -a; . var/platform.env; set +a`` and ``PYTHONPATH=src .venv/bin/python``:

  scripts/sglang_parity.py cases --eval EVAL_ID --out DIR
  scripts/sglang_parity.py serve NAME '{"VERSION": "MODEL_DIR"}' [--sglang-arg FLAG]   # prints URL#TOKEN
  scripts/sglang_parity.py compare DIR --a URL[#TOKEN]=VERSION --b URL[#TOKEN]=VERSION --label greedy-base
  scripts/sglang_parity.py stop NAME

``compare`` runs temperature 0 once per case and temperature 1.0 ``--samples`` times, then writes
``DIR/<label>.json`` and checks the doc's thresholds (greedy match >= 0.95, mean TV <= 0.1).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from alvarezgui.model import InferenceRequest, InvalidActionOutputError
from alvarezgui.model_http import HttpModelService

from alvarezgui.h800_launcher import CFS_ROOT as _CFS_ROOT, H800_KUBECONFIG, H800_TEMPLATE  # noqa: E402

# Cluster: ALVAREZ_H800_KUBECONFIG / ALVAREZ_H800_TEMPLATE; for h800-2 run with
# ALVAREZ_H800_KUBECONFIG=/home/github/h800-2.yaml ALVAREZ_H800_TEMPLATE=alvarez-template.
KUBECTL = ["kubectl", "--kubeconfig", H800_KUBECONFIG]
TEMPLATE = H800_TEMPLATE
PARITY_ROOT = _CFS_ROOT / "alvarez-runtime/sglang-parity"
SOURCE = Path(__file__).resolve().parents[1] / "src/alvarezgui"


def cases(eval_id: str, out: Path, states: int) -> None:
    """``states`` distinct screens from the first episode of each task, saved as PNG with the instruction."""
    from alvarezgui.artifacts import get
    from alvarezgui.config import Settings
    from alvarezgui.db import connect

    settings = Settings()
    with connect(settings) as connection:
        rows = connection.execute("""
            SELECT t.app_image, t.instruction, ep.episode_id, s.step_id, s.observation
            FROM tasks t JOIN episodes ep USING (task_id) JOIN steps s USING (episode_id)
            WHERE t.eval_id = %s ORDER BY t.app_image, t.created_at, ep.episode_id, s.step_id""", (eval_id,)).fetchall()
    chosen: dict[str, list[dict]] = {}
    episode: dict[str, str] = {}
    for row in rows:
        app_image = row["app_image"]
        episode.setdefault(app_image, row["episode_id"])
        picked = chosen.setdefault(app_image, [])
        hashes = {item["observation"]["screen_hash"] for item in picked}
        if row["episode_id"] == episode[app_image] and len(picked) < states and row["observation"]["screen_hash"] not in hashes:
            picked.append(row)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for app_image, picked in sorted(chosen.items()):
        for row in picked:
            name = f"{len(index):04d}-{row['step_id']}.png"
            (out / name).write_bytes(get(settings, row["observation"]["image_uri"]))
            index.append({"case": name, "instruction": row["instruction"], "app_image": app_image,
                          "episode_id": row["episode_id"], "step_id": row["step_id"]})
    (out / "cases.json").write_text(json.dumps(index, indent=2))
    print(f"{len(index)} cases from {len(chosen)} tasks in {out}")


def _endpoint(spec: str) -> tuple[HttpModelService, str]:
    url, version = spec.rsplit("=", 1)
    url, _, token = url.partition("#")
    return HttpModelService(url, timeout=300, token=token or None), version


def _ask(service: HttpModelService, version: str, case: dict, image: str, temperature: float,
         seed: int | None) -> dict:
    request = InferenceRequest(request_id=f"{case['case']}-{seed}", model_version=version,
                               instruction=case["instruction"], image_uri=image, temperature=temperature,
                               seed=seed, timeout_ms=300_000)
    try:
        response = service.infer(request)
        return {"raw": response.raw_output, "action": json.dumps(response.action, sort_keys=True)}
    except InvalidActionOutputError as exc:
        return {"raw": exc.raw_output, "action": "invalid"}


def total_variation(a: list[str], b: list[str]) -> float:
    left, right = Counter(a), Counter(b)
    return 0.5 * sum(abs(left[key] / len(a) - right[key] / len(b)) for key in left.keys() | right.keys())


def _jobs(index: list[dict], samples: int) -> list[tuple[dict, float, int | None]]:
    return [(case, temperature, seed) for case in index
            for temperature, seed in [(0.0, None), *((1.0, seed) for seed in range(samples))]]


def capture(directory: Path, spec: str, label: str, samples: int, workers: int, seed_offset: int = 0) -> None:
    """Run one endpoint over every case and save its raw answers.

    The two sides of a comparison need not be up at the same time: pods get preempted, and a
    side that dies halfway through wastes the other side's work. Capture each in turn, then
    ``compare`` the saved files. Answers land in ``<label>-partial.jsonl`` as they arrive, so a
    pod that dies mid-run resumes instead of starting over.
    """
    index = json.loads((directory / "cases.json").read_text())
    jobs = _jobs(index, samples)
    images = {case["case"]: "data:image/png;base64," + base64.b64encode((directory / case["case"]).read_bytes()).decode()
              for case in index}
    service, version = _endpoint(spec)
    partial = directory / f"{label}-partial.jsonl"
    meta_path = directory / f"{label}-partial.json"
    # Answers are keyed by job index, so they are only reusable under the exact same job list. A
    # different samples/seed/version/case set makes index N mean a different request.
    identity = {"samples": samples, "seed_offset": seed_offset, "version": version,
                "cases": hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()}
    done: dict[int, dict] = {}
    if partial.is_file():
        saved = json.loads(meta_path.read_text()) if meta_path.is_file() else None
        if saved != identity:
            raise SystemExit(f"{partial} was captured with {saved}, this run is {identity}; "
                             f"use another --label or delete the partial")
        for number, line in enumerate(partial.read_text().splitlines()):
            if not line.strip():
                continue
            try:
                answer = json.loads(line)
            except json.JSONDecodeError:  # A pod killed mid-write leaves a torn last line.
                print(f"discarding torn line {number} in {partial}", file=sys.stderr)
                break
            done[answer["index"]] = answer
        print(f"resuming {label}: {len(done)}/{len(jobs)} already captured", file=sys.stderr)
    else:
        meta_path.write_text(json.dumps(identity))

    def ask(job: tuple[int, tuple[dict, float, int | None]]) -> tuple[int, dict]:
        number, (case, temperature, seed) = job
        return number, _ask(service, version, case, images[case["case"]], temperature,
                            None if seed is None else seed + seed_offset)

    todo = [(number, job) for number, job in enumerate(jobs) if number not in done]
    started = time.monotonic()
    with ThreadPoolExecutor(workers) as pool, partial.open("a") as out:
        for finished, (number, answer) in enumerate(pool.map(ask, todo), 1):
            out.write(json.dumps({"index": number, **answer}, ensure_ascii=False) + "\n")
            out.flush()
            print(f"\r{label}: {len(done) + finished}/{len(jobs)} {time.monotonic() - started:.0f}s",
                  end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    answers = {json.loads(line)["index"]: json.loads(line) for line in partial.read_text().splitlines() if line.strip()}
    missing = [number for number in range(len(jobs)) if number not in answers]
    if missing:
        raise SystemExit(f"{label}: {len(missing)} answers missing (pod died?); rerun to resume")
    results = [{"raw": answers[number]["raw"], "action": answers[number]["action"]} for number in range(len(jobs))]
    path = directory / f"{label}-raw.json"
    path.write_text(json.dumps({"endpoint": spec.split("#")[0], "version": version, "samples": samples,
                                "seed_offset": seed_offset, "results": results}, ensure_ascii=False))
    print(f"captured {len(results)} answers to {path}")


def _side(spec: str, directory: Path, samples: int, pool_size: int, offset: int,
          expected: int | None = None) -> list[dict]:
    """Answers for one side, from a live endpoint or from a capture file (``@path``)."""
    if spec.startswith("@"):
        path = Path(spec[1:]) if Path(spec[1:]).is_absolute() else directory / spec[1:]
        saved = json.loads(path.read_text())
        if saved["samples"] != samples:
            raise SystemExit(f"{spec}: captured with {saved['samples']} samples, comparing {samples}")
        if saved["seed_offset"] != offset:
            raise SystemExit(f"{spec}: captured with seed offset {saved['seed_offset']}, comparing {offset}")
        # A short file (half a capture, or cases.json changed since) would silently shorten the slices
        # the comparison walks, so the numbers would come from mismatched rows.
        if expected is not None and len(saved["results"]) != expected:
            raise SystemExit(f"{spec}: {len(saved['results'])} answers, this comparison needs {expected}; "
                             f"recapture it")
        return saved["results"]
    index = json.loads((directory / "cases.json").read_text())
    images = {case["case"]: "data:image/png;base64," + base64.b64encode((directory / case["case"]).read_bytes()).decode()
              for case in index}
    jobs = _jobs(index, samples)
    service, version = _endpoint(spec)
    with ThreadPoolExecutor(pool_size) as pool:
        return list(pool.map(lambda job: _ask(service, version, job[0], images[job[0]["case"]], job[1],
                                              None if job[2] is None else job[2] + offset), jobs))


def compare(directory: Path, a: str, b: str, label: str, samples: int, workers: tuple[int, int],
            b_seed_offset: int = 0) -> bool:
    jobs = _jobs(json.loads((directory / "cases.json").read_text()), samples)
    started = time.monotonic()
    with ThreadPoolExecutor(2) as sides:
        left, right = (future.result() for future in [
            sides.submit(_side, a, directory, samples, workers[0], 0, len(jobs)),
            sides.submit(_side, b, directory, samples, workers[1], b_seed_offset, len(jobs))])
    per_case, matches, distances = [], 0, []
    for start in range(0, len(jobs), samples + 1):
        case = jobs[start][0]
        greedy_a, greedy_b = left[start], right[start]
        sampled_a = [item["action"] for item in left[start + 1:start + samples + 1]]
        sampled_b = [item["action"] for item in right[start + 1:start + samples + 1]]
        distance = total_variation(sampled_a, sampled_b) if samples else None
        matches += greedy_a["raw"] == greedy_b["raw"]
        if distance is not None:
            distances.append(distance)
        per_case.append({"case": case["case"], "greedy_a": greedy_a["raw"], "greedy_b": greedy_b["raw"],
                         "same_action": greedy_a["action"] == greedy_b["action"], "tv": distance,
                         "samples_a": dict(Counter(sampled_a)), "samples_b": dict(Counter(sampled_b))})
    def describe(spec: str) -> str:
        # A side may be a live endpoint (URL[#TOKEN]=VERSION) or a saved capture (@file).
        return spec[1:] if spec.startswith("@") else spec.split("#")[0] + "=" + spec.rsplit("=", 1)[1]

    report = {"a": describe(a), "b": describe(b),
              "cases": len(per_case), "samples": samples, "seconds": round(time.monotonic() - started),
              "greedy_match": matches / len(per_case),
              "greedy_same_action": sum(item["same_action"] for item in per_case) / len(per_case),
              "mean_tv": sum(distances) / len(distances) if distances else None, "per_case": per_case}
    report["pass"] = report["greedy_match"] >= 0.95 and (report["mean_tv"] is None or report["mean_tv"] <= 0.1)
    (directory / f"{label}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({key: value for key, value in report.items() if key != "per_case"}, indent=2))
    return report["pass"]


def _kube(*args: str, stdin: str | None = None) -> str:
    return subprocess.run([*KUBECTL, *args], input=stdin, capture_output=True, text=True, check=True).stdout


def serve(name: str, models: dict, sglang_args: list[str], cards: int = 1, backend: str = "sglang") -> None:
    """One adapter pod built like an evaluation service; ``models`` is spec.json's ``models``
    (``{version: path}`` or ``{version: {path, backend, merged_copy?}}``).

    ``backend="hf"`` serves the same weights through transformers instead, for an A/B on one model.
    """
    from alvarezgui.h800_launcher import (CFS_ROOT, SERVE_POD_SCRIPT, SGLANG_POD_SCRIPT, deployment_manifest,
                                          tensor_parallel_size)

    work = PARITY_ROOT / name
    if work.exists():
        raise SystemExit(f"{work} exists; stop {name} first")
    shutil.copytree(SOURCE, work / "src/alvarezgui", ignore=shutil.ignore_patterns("__pycache__"))
    token = work / "token"
    token.touch(mode=0o600)
    token.write_text(base64.urlsafe_b64encode(__import__("os").urandom(24)).decode())
    # --cards defaults to 0 meaning "size it from the weights"; 1 and up are taken as given, so a
    # caller can force one card on a model that would normally get two.
    if not cards:
        cards = max(tensor_parallel_size(path if isinstance(path, str) else path["path"])
                    for path in models.values())
    spec = {"models": models, "sglang_memory": 0.8, "sglang_args": list(sglang_args)}
    if cards != 1:
        spec["cards"] = cards
        if backend == "sglang":
            spec["sglang_args"] = [*spec["sglang_args"], "--tp-size", str(cards)]
    (work / "spec.json").write_text(json.dumps(spec, indent=2))
    script = SGLANG_POD_SCRIPT if backend == "sglang" else SERVE_POD_SCRIPT
    (work / "pod.sh").write_text(script.format(work=work, root=CFS_ROOT, src=work / "src"))
    deployment = f"alvarez-parity-{name}"
    template = json.loads(_kube("get", "deployment", TEMPLATE, "-o", "json"))
    _kube("apply", "-f", "-", stdin=json.dumps(
        deployment_manifest(template, deployment, f"parity-{name}", work / "pod.sh", cards=cards)))
    print(f"created {deployment} (backend={backend} cards={cards}); waiting for {work / 'ready.json'}",
          file=sys.stderr)
    deadline = time.monotonic() + 1800  # First image pull is about 6 minutes.
    while not (work / "ready.json").exists():
        if (work / "FAILED").exists() or time.monotonic() > deadline:
            raise SystemExit("sglang adapter failed: " + ((work / "FAILED").read_text() if (work / "FAILED").exists()
                                                           else "not ready after 30 minutes"))
        time.sleep(10)
    pods = json.loads(_kube("get", "pods", "-l", f"gpu-be-label={deployment}", "-o", "json"))["items"]
    address = next(pod["status"]["podIP"] for pod in pods if pod["status"].get("phase") == "Running")
    print(f"http://{address}:{json.loads((work / 'ready.json').read_text())['port']}#{token.read_text()}")


def stop(name: str) -> None:
    _kube("delete", "deployment", f"alvarez-parity-{name}", "--ignore-not-found", "--wait=false")
    (PARITY_ROOT / name / "token").unlink(missing_ok=True)
    print(f"deleted alvarez-parity-{name}; logs stay in {PARITY_ROOT / name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("cases")
    p.add_argument("--eval", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--states", type=int, default=2)
    p = commands.add_parser("serve")
    p.add_argument("name")
    p.add_argument("models", type=json.loads, help='spec.json models, e.g. \'{"v": "/ainf-cfs/.../model"}\'')
    p.add_argument("--sglang-arg", action="append", default=[], help="extra sglang.launch_server flag; may repeat")
    p.add_argument("--cards", type=int, default=0,
                   help="GPUs to request; 0 (default) sizes them from the weights")
    p.add_argument("--backend", choices=("sglang", "hf"), default="sglang")
    p = commands.add_parser("capture")
    p.add_argument("directory", type=Path)
    p.add_argument("--endpoint", required=True, help="URL[#TOKEN]=VERSION")
    p.add_argument("--label", required=True)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed-offset", type=int, default=0)
    p = commands.add_parser("compare")
    p.add_argument("directory", type=Path)
    p.add_argument("--a", required=True, help="reference, e.g. http://127.0.0.1:18081=policy-merged")
    p.add_argument("--b", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--workers", type=int, nargs=2, default=(2, 16), metavar=("A", "B"))
    p.add_argument("--b-seed-offset", type=int, default=0, help="e.g. 1000 for a same-endpoint noise baseline")
    p = commands.add_parser("stop")
    p.add_argument("name")
    args = parser.parse_args()
    if args.command == "cases":
        cases(args.eval, args.out, args.states)
    elif args.command == "capture":
        capture(args.directory, args.endpoint, args.label, args.samples, args.workers, args.seed_offset)
    elif args.command == "serve":
        serve(args.name, args.models, args.sglang_arg, args.cards, args.backend)
    elif args.command == "compare":
        sys.exit(0 if compare(args.directory, args.a, args.b, args.label, args.samples, tuple(args.workers),
                         args.b_seed_offset) else 1)
    else:
        stop(args.name)


if __name__ == "__main__":
    main()
