#!/usr/bin/env python3
"""Launch the Bokeh corner picker on one or more stitched images.

    pick-corners IMG [IMG ...]                       # explicit images, in order
    pick-corners --config processing.yaml            # every series/device without corners
    pick-corners --config processing.yaml --all      # every series/device (re-check)

Picks are saved after every click to a sidecar YAML (default: processing.corners.yaml
next to the config, or ./corners.picked.yaml for explicit images). Rerunning resumes
from it. Copy each series' `corners:` line from it into processing.yaml.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from mercury.pipeline.config import ConfigError
from mercury.pipeline.corner_queue import (CornerQueueError, queue_from_config, queue_from_images,
                                           sidecar_path)


def build(args):
    """(queue, sidecar path) from the command line."""
    if args.config and args.images:
        raise CornerQueueError("give either images or --config, not both")
    if args.config:
        queue = queue_from_config(args.config, include_all=args.all)
        out = Path(args.out) if args.out else sidecar_path(args.config)
    elif args.images:
        if args.all:
            raise CornerQueueError("--all only applies with --config")
        queue = queue_from_images(args.images)
        out = Path(args.out) if args.out else Path.cwd() / "corners.picked.yaml"
    else:
        raise CornerQueueError("give one or more stitched images, or --config processing.yaml")
    missing = [it["image"] for it in queue if not os.path.isfile(it["image"])]
    if missing:
        raise CornerQueueError("image(s) not found:\n  " + "\n  ".join(missing))
    return queue, out.resolve()


def main():
    parser = argparse.ArgumentParser(description="Launch the Bokeh corner picker app.")
    parser.add_argument("images", nargs="*", help="Stitched image(s) to pick corners on, in order.")
    parser.add_argument("--config", help="processing.yaml: queue every series/device that has no corners.")
    parser.add_argument("--all", action="store_true", help="With --config: queue every series/device.")
    parser.add_argument("--out", help="Sidecar YAML for the picks (also the resume state).")
    parser.add_argument("--port", type=int, default=None,
                        help="Port for the Bokeh server (default: Bokeh's default, usually 5006).")
    args = parser.parse_args()

    try:
        queue, out = build(args)
    except (CornerQueueError, ConfigError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    if not queue:
        print("Nothing to pick: every series/device already has corners (use --all to re-check).")
        return

    fd, qpath = tempfile.mkstemp(prefix="pick_corners_", suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(queue, f)
    print(f"{len(queue)} image(s) to pick: " + ", ".join(it["label"] for it in queue))
    print(f"Picks are saved to {out} after every click. Ctrl-C to quit.")

    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    cmd = ["bokeh", "serve", os.path.join(scripts_dir, "corner_picker.py"), "--show"]
    if args.port is not None:
        cmd.extend(["--port", str(args.port)])
    cmd.extend(["--args", qpath, str(out)])
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error launching Bokeh app: {e}", file=sys.stderr)
        sys.exit(e.returncode)
    except KeyboardInterrupt:
        pass
    finally:
        os.unlink(qpath)
        if out.exists():
            print(f"\nPicks in {out}:\n\n{out.read_text()}")


if __name__ == "__main__":
    main()
