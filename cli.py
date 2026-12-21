"""Thin entry-point shim. All logic lives in `harness.app` so it is reloadable.

Keep this file minimal: adding CLI flags, changing REPL behavior, or wiring new
dispatch paths should all be done in `harness/app.py` rather than here.
"""

from __future__ import annotations

from harness.app import build_argparser, run


def main() -> None:
    run(build_argparser().parse_args())


if __name__ == "__main__":
    main()
