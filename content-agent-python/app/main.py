"""
main.py - command line entry point.

  python -m app.main              run once now (real email if SMTP is set)
  python -m app.main --dry-run    run once, print the email instead of sending
  python -m app.main --schedule   run every day at RUN_HOUR (default 7 AM, TZ from .env)
"""
from __future__ import annotations

import argparse
import json
import logging

from .config import get_settings
from .runner import build_deps, run_once


def main() -> None:
    parser = argparse.ArgumentParser(description="AI content agent")
    parser.add_argument("--dry-run", action="store_true", help="print emails instead of sending them")
    parser.add_argument("--schedule", action="store_true", help="run daily at RUN_HOUR")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    settings = get_settings()
    if args.schedule:
        from apscheduler.schedulers.blocking import BlockingScheduler
        sched = BlockingScheduler(timezone=settings.timezone)
        sched.add_job(lambda: run_once(build_deps(settings)), "cron", hour=settings.run_hour, minute=0)
        logging.info("scheduled daily at %02d:00 %s. Ctrl+C to stop.", settings.run_hour, settings.timezone)
        sched.start()
    else:
        print(json.dumps(run_once(build_deps(settings, dry_run=args.dry_run)), indent=2))


if __name__ == "__main__":
    main()
