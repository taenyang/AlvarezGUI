"""Assemble and verify the OSWorld office pilot offline; never register or start training."""

import argparse
import json
from pathlib import Path

from alvarezgui.osworld_v4_release import build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("office", type=Path, help="office collector export directory")
    parser.add_argument("long", type=Path, help="long collector export directory")
    parser.add_argument("dest", type=Path, help="new candidate directory")
    parser.add_argument("--outline", type=Path, help="final outline-resampling export directory")
    parser.add_argument("--refill", type=Path, help="independent refill export directory")
    parser.add_argument(
        "--image-root", type=Path, help="final serving directory for absolute training image paths"
    )
    parser.add_argument(
        "--preview", action="store_true", help="allow incomplete quotas, always ineligible for release"
    )
    report = build(**vars(parser.parse_args()))
    print(json.dumps({k: v for k, v in report.items() if k not in ("added", "visual_review")}, indent=2))


if __name__ == "__main__":
    main()
