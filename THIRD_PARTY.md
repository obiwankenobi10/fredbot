# Third-party code, data and licences

No third-party code or data is copied into this repository. Fred uses the packages below as
dependencies, installed from PyPI by `setup.cmd`; none is bundled here. Rows marked "duties"
carry licence obligations worth knowing before you redistribute a build (for example a
PyInstaller executable made with `launcher/companion.spec`).

| Name | Licence | Where in this repo | How used (dependency / copied / data) |
|---|---|---|---|
| claude-agent-sdk | MIT (the Claude Code CLI it ships is under Anthropic's own terms) | `requirements.txt` | dependency: Fred's brain |
| python-telegram-bot | LGPL-3.0-only (duties) | `requirements.txt` | dependency, unmodified: the Telegram interface |
| httpx | BSD-3-Clause | `requirements.txt` | dependency |
| psutil | BSD-3-Clause | `requirements.txt` | dependency |
| keyring | MIT | `requirements.txt` | dependency: Windows Credential Locker |
| imap-tools | Apache-2.0 | `requirements.txt` | dependency: optional mail digests |
| tweepy | MIT | `requirements.txt` | dependency: optional X reading and posting |
| pyarrow | Apache-2.0 | `requirements-optional.txt`, `requirements-dev.txt` | optional dependency: `read_table` |
| openpyxl | MIT | `requirements-optional.txt`, `requirements-dev.txt` | optional dependency: `read_table` for .xlsx |
| PyMuPDF | AGPL-3.0 or commercial (duties) | `requirements-optional.txt` | optional dependency, not installed by default: paper images for X posts (`agent/actions/paper_image.py`) |
| PyInstaller | GPL-2.0 with a bootloader exception | not listed; only if you build `launcher/` | build tool, optional |
| pytest, pytest-asyncio | MIT, Apache-2.0 | `requirements-dev.txt` | test dependencies |
