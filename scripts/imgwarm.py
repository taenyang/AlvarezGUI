"""Warm H800_IMAGE on the listed nodes: one pod pinned to each, deleted as soon as it is Running.

Usage: imgwarm.py <kubeconfig> <template-deployment> <nodes-file> [deadline-minutes]

The BE namespace's volcano webhook rejects CPU-only pods and any cpu/memory request, so each pod declares
the minimum baidu.com/gpu_*_best_effort (1/1/1) it takes to be admitted. Running is enough: the container
starts only after the pull. A pod still not Running at the deadline (node gone, not in this cluster) is
deleted too.

Pods take the template's priorityClassName (system-cluster-critical since 12-16), so on a full node they
preempt priority-0 pods. Leave nodes running our own training out of <nodes-file>.
"""
import json, subprocess, sys, time

kubeconfig, template_name, nodes_file = sys.argv[1], sys.argv[2], sys.argv[3]
deadline_minutes = int(sys.argv[4]) if len(sys.argv) > 4 else 45
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
from alvarezgui.h800_launcher import H800_IMAGE as IMAGE  # noqa: E402  (ALVAREZ_H800_IMAGE in var/platform.env)
kube = ["kubectl", "--kubeconfig", kubeconfig]

tpl = json.loads(subprocess.check_output(kube + ["get", "deployment", template_name, "-o", "json"]))
ns, tspec, tmeta = tpl["metadata"]["namespace"], tpl["spec"]["template"]["spec"], tpl["spec"]["template"]["metadata"]
queue = {k: v for k, v in tmeta.get("labels", {}).items() if "queue-name" in k}
annotations = {k: v for k, v in tmeta.get("annotations", {}).items() if "queue-name" in k}
gpu = {"baidu.com/gpu_count_best_effort": "1", "baidu.com/gpu_core_best_effort": "1",
       "baidu.com/gpu_memory_best_effort": "1"}
nodes = sorted({line.strip() for line in open(nodes_file) if line.strip()})


def manifest(name: str, node: str) -> dict:
    return {
        "apiVersion": "v1", "kind": "Pod",
        "metadata": {"name": name, "namespace": ns, "annotations": annotations,
                     "labels": {"gpu-be-label": name, "alvarez-imgwarm": "1", **queue}},
        "spec": {
            "schedulerName": tspec.get("schedulerName"), "hostNetwork": tspec.get("hostNetwork", False),
            "nodeSelector": tspec.get("nodeSelector"), "tolerations": tspec.get("tolerations"),
            "priorityClassName": tspec.get("priorityClassName"),
            "restartPolicy": "Never", "terminationGracePeriodSeconds": 0,
            "affinity": {"nodeAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": {"nodeSelectorTerms": [
                {"matchExpressions": [{"key": "kubernetes.io/hostname", "operator": "In", "values": [node]}]}]}}},
            "containers": [{"name": "warm", "image": IMAGE, "imagePullPolicy": "IfNotPresent",
                            "command": ["/bin/sleep", "600"], "resources": {"requests": gpu, "limits": gpu}}],
        },
    }


def delete(name: str) -> None:
    subprocess.run(kube + ["-n", ns, "delete", "pod", name, "--ignore-not-found", "--wait=false"],
                   capture_output=True)


pending: dict[str, str] = {}
for index, node in enumerate(nodes):
    name = f"alvarez-imgwarm-{index:03d}"
    r = subprocess.run(kube + ["apply", "-f", "-"], input=json.dumps(manifest(name, node)),
                       text=True, capture_output=True)
    if r.returncode:
        print(f"{node} apply failed: {r.stderr.strip()[-200:]}", flush=True)
    else:
        pending[name] = node
print(f"{len(pending)}/{len(nodes)} pods created", flush=True)

start, results = time.time(), {}
try:
    while pending:
        pods = json.loads(subprocess.check_output(
            kube + ["-n", ns, "get", "pods", "-l", "alvarez-imgwarm=1", "-o", "json"]))["items"]
        by_name = {p["metadata"]["name"]: p for p in pods}
        expired = time.time() - start > deadline_minutes * 60
        for name in list(pending):
            pod = by_name.get(name)
            phase = pod["status"].get("phase", "Unknown") if pod else "Gone"
            reasons = [c.get("state", {}).get("waiting", {}).get("reason")
                       for c in (pod or {}).get("status", {}).get("containerStatuses", [])]
            pull_failed = any(reason in ("ErrImagePull", "ImagePullBackOff", "InvalidImageName") for reason in reasons)
            if phase in ("Running", "Succeeded", "Failed", "Gone") or pull_failed or expired:
                node = pending.pop(name)
                delete(name)
                outcome = "pull-failed" if pull_failed else phase if not expired or phase == "Running" else f"timeout/{phase}"
                results[node] = outcome
                print(f"{time.strftime('%H:%M:%S')} {node} {name} -> {outcome}", flush=True)
        time.sleep(10)
finally:
    for name in pending:  # interrupted: leave nothing behind
        delete(name)

summary: dict[str, int] = {}
for outcome in results.values():
    summary[outcome] = summary.get(outcome, 0) + 1
print(f"done in {int(time.time() - start)}s: {summary}", flush=True)
for node, outcome in sorted(results.items()):
    if outcome != "Running":
        print(f"  {node}: {outcome}", flush=True)
