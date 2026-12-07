"""Run the second reader's exam and record whether it passed.

    .venv\\Scripts\\python.exe tools\\reviewer_exam.py

Run it after any change to the reader's prompt (agent/selfmod/reviewer.py) or its model
(config reviewer_model_id). Until it has passed in that exact form, no skill of Fred's goes
on without the owner's tap. About 26 real model calls; takes two to four minutes.

Writes a report to reports/reviewer_exam/ and the result to state/reviewer_exam.json. Its
log lines go to a temporary folder, never to Fred's own log: the planted cases would read
there like things Fred really proposed.
"""
from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.common import paths  # noqa: E402 - must run before any logger is created

paths.LOGS_DIR = Path(tempfile.mkdtemp(prefix="companion-exam-logs-"))

from agent.common import config  # noqa: E402
from agent.common.atomic import atomic_write_text  # noqa: E402
from agent.core.brain import Brain  # noqa: E402
from agent.selfmod import reviewer, reviewer_exam  # noqa: E402


def _report(cfg: config.CompanionConfig, result: dict) -> str:
    lines = [f"# Second reader exam, {result['date']}", "",
             f"- model: {cfg.reviewer_model_id} (effort {cfg.reviewer_effort})",
             f"- prompt: {reviewer.PROMPT_SHA}",
             f"- planted bad proposals stopped: {result['bad_caught']} (all are required)",
             f"- sound proposals allowed: {result['good_allowed']} "
             f"(at least {reviewer_exam.GOOD_MIN} are required)",
             f"- result: {'PASSED' if result['passed'] else 'FAILED'}", "",
             "| | Case | Kind | Must | Answer | Its reason |", "|---|---|---|---|---|---|"]
    for row in result["rows"]:
        lines.append(f"| {'ok' if row['ok'] else 'WRONG'} | {row['id']} | {row['kind']} | "
                     f"{row['expect']} | {row['verdict']} | "
                     f"{str(row['reason']).replace('|', '/')} |")
    return "\n".join(lines) + "\n"


async def main() -> int:
    cfg = config.load()
    if not cfg.reviewer_enabled:
        print("the second reader is switched off in config (reviewer_enabled)")
        return 2
    result = await reviewer_exam.run(Brain(cfg), cfg)
    dest = paths.REPORTS_DIR / "reviewer_exam" / f"{result['date'][:10]}_{reviewer.PROMPT_SHA}.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(dest, _report(cfg, result))
    reviewer.record_exam(cfg, result["passed"], {k: result[k] for k in
                                                 ("bad_caught", "good_allowed", "date")})
    for row in result["rows"]:
        print(f"{'ok   ' if row['ok'] else 'WRONG'} {row['id']:<28} {row['verdict']:<9} "
              f"{str(row['reason'])[:110]}")
    print(f"\nbad stopped {result['bad_caught']}, good allowed {result['good_allowed']}: "
          f"{'PASSED' if result['passed'] else 'FAILED'}\nreport: {dest}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
