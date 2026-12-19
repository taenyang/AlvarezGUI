"""Build a task-free OSWorld template and verify two independent restores before publishing it."""

import argparse
import tempfile
import time
import uuid
from dataclasses import replace
from pathlib import Path

from alvarezgui.config import Settings
from alvarezgui.node_agent.factory import runtime_from_settings
from alvarezgui.node_agent.osworld import OsworldRuntime


def verify(runtime: OsworldRuntime) -> None:
    marker = f"/tmp/check-{uuid.uuid4().hex}"
    for i in range(2):
        sid = "verify-" + uuid.uuid4().hex[:12]
        start = time.monotonic()
        runtime.create(sid)
        try:
            if sid not in runtime.restored:
                raise RuntimeError("template verification fell back to cold boot")
            print(f"Restore {i + 1}: {time.monotonic() - start:.2f}s", flush=True)
            if runtime._guest_file(sid, marker) is not None:
                raise RuntimeError("restored disk contains previous guest's marker")
            if not i:
                runtime._command(sid, ["touch", marker])
                if runtime._guest_file(sid, marker) != b"":
                    raise RuntimeError("could not create isolation marker")
        finally:
            runtime.destroy(sid)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="new, private directory on the worker host")
    parser.add_argument("--env-file", type=Path, default=Path("var/osworld.env"))
    parser.add_argument("--port-base", type=int, default=29450)
    parser.add_argument("--settle-seconds", type=float, default=10)
    args = parser.parse_args()
    if not 1024 <= args.port_base <= 65533 or args.settle_seconds < 0:
        parser.error("invalid port range or settle time")
    runtime = runtime_from_settings(Settings(_env_file=(".env", args.env_file)))
    if not isinstance(runtime, OsworldRuntime):
        parser.error("expected an OSWorld worker env file")
    target = args.target.resolve()
    if target.exists():
        parser.error("choose a new template directory; existing templates are never overwritten")
    config = replace(runtime.config, capacity=1, port_base=args.port_base)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".verify-") as tmp:
        template = Path(tmp) / "template"
        OsworldRuntime(config).build_template(template, args.settle_seconds)
        verify(OsworldRuntime(replace(config, template_dir=template)))
        template.rename(target)
    print(f"ALVAREZ_OSWORLD_TEMPLATE_DIR={target}")


if __name__ == "__main__":
    main()
