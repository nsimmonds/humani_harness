"""Check every bundled manifest routes to the intended handler."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from harness.core_loop import HarnessLoop
from harness.model_tools import build_model_tools, registered_tools


CASES = {
    "run_command": ("_run_command", ()),
    "run_tests": ("_dispatch_run_tests", ()),
    "read_file": ("_read_file", ()),
    "recall_tool_result": ("_recall_tool_result", ()),
    "remember": ("_remember", ()),
    "recall": ("_recall", ()),
    "git": ("_dispatch_git", ()),
    "ls": ("_list_workspace", ("ls",)),
    "find": ("_list_workspace", ("find",)),
    "grep": ("_grep_workspace", ()),
    "repo_grep": ("_repo_search", ("repo_grep",)),
    "grep_results": ("_repo_search", ("grep_results",)),
    "edit_file": ("_edit_file", ()),
    "subagent": ("_plan_subagent", ()),
}


def test_every_bundled_tool_has_a_dispatch_case():
    assert set(registered_tools()) == CASES.keys()


@pytest.mark.parametrize("name", CASES)
def test_bundled_tool_schema_and_dispatch(name):
    method, prefix = CASES[name]
    handler = Mock(return_value=("test result", False))
    loop = SimpleNamespace(
        plan_mode=name == "subagent", memory_store=object(), tool_result_store=object(),
        _memory_write_scopes=lambda: ("repo", "user"), **{method: handler},
    )
    schemas = [schema for schema in build_model_tools(loop) if schema["name"] == name]
    assert len(schemas) == 1
    assert schemas[0]["parameters"]["type"] == "object"
    arguments = {"probe": "arguments"}
    assert HarnessLoop._dispatch_tool(loop, name, arguments, source_event_id="source") == (
        "test result", False,
    )
    suffix = ("source",) if name == "remember" else ()
    handler.assert_called_once_with(*prefix, arguments, *suffix)
