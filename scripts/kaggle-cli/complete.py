"""Expose the installed Kaggle CLI's argparse parser to shell completion."""

import argparse
import os
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from unittest.mock import patch

import argcomplete
from argcomplete.completers import FilesCompleter


LOCAL_PATH_ARGS = {
    "env_file", "example_file", "file", "file_path", "folder", "local_paths", "output", "path",
}
complete_files = FilesCompleter()


def complete_local_path(*, prefix, action, parser, **kwargs):
    # The download commands also use file_name, for files hosted on Kaggle.
    command = parser.get_default("func")
    if action.dest in LOCAL_PATH_ARGS or (
        action.dest == "file_name" and getattr(command, "__name__", "") == "competition_submit_cli"
    ):
        return complete_files(prefix)
    return []


def complete(parser: argparse.ArgumentParser, *args, **kwargs):
    # Stop at argument parsing: never dispatch a Kaggle command from completion.
    # Kaggle replaces argparse's subparser choices mapping with a display list.
    # argcomplete expects the standard mapping to actual subparsers.
    def restore_choices(current):
        for action in current._actions:
            if isinstance(action, argparse._SubParsersAction):
                action.choices = action._name_parser_map
                for child in action.choices.values():
                    restore_choices(child)

    restore_choices(parser)
    argcomplete.autocomplete(
        parser, always_complete_options=False, default_completer=complete_local_path
    )
    raise SystemExit(0)


def main() -> None:
    if not os.environ.get("_ARGCOMPLETE"):
        return
    # Kaggle authenticates at import time. Disable token lookup and OAuth loading
    # during that import so pressing Tab does not contact Kaggle or refresh tokens.
    import kagglesdk

    with (
        patch.object(kagglesdk, "get_access_token_from_env", return_value=(None, None)),
        patch.object(kagglesdk.KaggleCredentials, "load", return_value=None),
        redirect_stdout(StringIO()),
        redirect_stderr(StringIO()),
    ):
        from kaggle.cli import main as kaggle_main

    with patch.object(argparse.ArgumentParser, "parse_args", complete):
        kaggle_main()


if __name__ == "__main__":
    main()
