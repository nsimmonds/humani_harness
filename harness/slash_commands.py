"""Slash-command definitions shared by REPL dispatch and help."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SlashCommand:
    summary: str
    handler: str | None = None  # None exits the REPL.
    usage: str = ""
    full_line: bool = False
    background: bool = False


_EXIT_COMMAND = SlashCommand("Exit the REPL (also quit or exit).")
SLASH_COMMANDS = {
    "/help": SlashCommand("Show the help file.", "handle_help"),
    "/plan": SlashCommand("Enter or inspect plan mode, or exit it with off.", "handle_plan", "[<prompt>|off]"),
    "/session": SlashCommand("Show the active session.", "handle_session"),
    "/image": SlashCommand("Attach a clipboard or file image to the next prompt, or clear it.", "handle_image", "[<path>|--clear]"),
    "/reload": SlashCommand("Reload the harness.", "handle_reload"),
    "/trust-tool": SlashCommand("Trust a workspace tool version for this session.", "handle_trust_tool", "<name>"),
    "/undo": SlashCommand("Preview and undo Humani’s latest file-edit turn.", "handle_undo"),
    "/model": SlashCommand("Show or switch the active model.", "handle_model_switch", "[backend] [model]", full_line=True),
    "/fork": SlashCommand("Branch the transcript.", "handle_fork", "[event_id]", full_line=True),
    "/reveal": SlashCommand("Show recorded scratchpads.", "handle_reveal", "[N|all]", full_line=True),
    "/browse": SlashCommand("Browse turns and tool results.", "handle_browse"),
    "/subagent": SlashCommand("Run a read-only subagent.", "handle_subagent", "[??]<prompt>"),
    "/subagent-start": SlashCommand("Start a read-only subagent in the background.", "handle_subagent", "[??]<prompt>", background=True),
    "/subagent-collect": SlashCommand("Collect a background subagent result.", "handle_subagent_collect", "<job_id>"),
    "/quit": _EXIT_COMMAND,
    "/exit": _EXIT_COMMAND,
}
