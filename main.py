"""The command line: python main.py <command>. Run it without a command to see the list."""

import argparse
import getpass
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import uvicorn

import api
import config
import db
import evaluate
import ingest

COMMANDS = {
    "demo": "write the made-up demo files",
    "steel": "download the real UCI steel data and count the faults",
    "add-user": "create a user: add-user <name> <viewer|operator|approver|admin>",
    "serve": "start the API and dashboard on http://127.0.0.1:8000",
    "report": "print the calculated investigation report",
    "backup": "copy all databases: backup <new folder>",
    "restore": "restore all databases: restore <backup folder>",
    "eval": "measure search, and answers too if AI is on",
    "load": "measure response times with 1, 10 and 50 users",
}


def serve() -> None:
    """Start the web server. In Docker, HOST is 0.0.0.0 inside the container only."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    host = config.setting("HOST", "127.0.0.1")
    port = int(config.setting("PORT", "8000"))
    uvicorn.run(api.app, host=host, port=port, proxy_headers=config.BEHIND_PROXY, access_log=False)


def run(command: str, values: list[str]) -> None:
    """Run one command."""
    if command == "demo":
        print(f"Wrote {ingest.create_demo_data(config.DEMO_DIR)} made-up files to {config.DEMO_DIR}")
    elif command == "steel":
        print("Verified:", ", ".join(ingest.download_steel()))
        print(json.dumps(ingest.steel_summary()["counts"], indent=2))
    elif command == "add-user" and len(values) == 2:
        api.add_user(values[0], getpass.getpass("Password (at least 12 characters): "), values[1])
        print(f"Saved {values[0]} as {values[1]}")
    elif command == "serve":
        serve()
    elif command == "report":
        print(ingest.investigation_report())
    elif command == "backup":
        target = Path(values[0]) if values else config.LOCAL_DIR / f"backup-{datetime.now():%Y%m%d-%H%M%S}"
        print("Copied", ", ".join(db.copy_all(config.LOCAL_DIR, target)), "to", target)
    elif command == "restore" and values:
        print("Restored", ", ".join(db.copy_all(Path(values[0]), config.LOCAL_DIR)), "to", config.LOCAL_DIR)
    elif command == "eval":
        evaluate.run_all()
    elif command == "load":
        evaluate.load_test()
    else:
        raise ValueError(COMMANDS[command])


def main() -> int:
    """Read the command and turn expected errors into one short line."""
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    help_text = "\n".join(f"  {name:10s}{text}" for name, text in COMMANDS.items())
    style = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(description="EvidenceOps", epilog=help_text, formatter_class=style)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("values", nargs="*")
    arguments = parser.parse_args()
    try:
        run(arguments.command, arguments.values)
    except (ValueError, OSError, RuntimeError) as error:
        print("Stopped:", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
