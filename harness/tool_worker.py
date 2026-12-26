"""Run one approved workspace tool in a separate Python process."""
from __future__ import annotations

import json
from hashlib import sha256
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace


def main() -> None:
    script, digest, function, payload = sys.argv[1:]
    source = Path(script).read_bytes()
    if sha256(source).hexdigest() != digest:
        raise ValueError("Workspace tool changed before execution")
    arguments, source_event_id = json.loads(payload)
    context = SimpleNamespace(repo_root=Path.cwd())
    namespace = {"__file__": script, "__name__": "_humani_workspace_tool"}
    with redirect_stdout(sys.stderr):
        exec(compile(source, script, "exec"), namespace)
        handler = namespace[function]
        content, is_error = handler(context, arguments, source_event_id)
    if not isinstance(content, str) or not isinstance(is_error, bool):
        raise TypeError("tool handler must return (str, bool)")
    print(json.dumps([content, is_error]))


if __name__ == "__main__":
    main()
