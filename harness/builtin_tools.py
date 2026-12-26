"""Entrypoints for bundled tool manifests."""


def _method(name, *prefix, source=False):
    def execute(context, arguments, source_event_id):
        extra = (source_event_id,) if source else ()
        return getattr(context, name)(*prefix, arguments, *extra)
    return execute


run_command = _method('_run_command')
run_tests = _method('_dispatch_run_tests')
read_file = _method('_read_file')
recall_tool_result = _method('_recall_tool_result')
remember = _method('_remember', source=True)
recall = _method('_recall')
git = _method('_dispatch_git')
ls = _method('_list_workspace', 'ls')
find = _method('_list_workspace', 'find')
grep = _method('_grep_workspace')
repo_grep = _method('_repo_search', 'repo_grep')
grep_results = _method('_repo_search', 'grep_results')
edit_file = _method('_edit_file')
subagent = _method('_plan_subagent')
