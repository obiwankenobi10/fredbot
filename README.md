# Fred

A personal AI agent that lives on your Windows PC, talks to you on Telegram, and asks your
permission with a tap before it changes anything.

**Status:** early. Windows only in this version.

Fred is not a chat window. He runs all the time in the background, keeps his own memory
between conversations, reads and researches on his own schedule, and writes to you when he
has something worth saying. Each time he wakes up to think and act (a *waking*) costs model
tokens. Anything that changes the world outside his own notes (a
change to his own code, a new skill, a post, a tool that writes) reaches you first as a card
in Telegram with Approve and Deny buttons.

## What is different about Fred

| Feature | What it means for you |
|---|---|
| **Approval with a tap** | Code changes, new skills, policy changes, outside posts and any tool that writes wait for your tap on a card that shows what will happen. Nothing is approved by silence. |
| **Self-change behind approval** | Fred can propose changes to his own code. Each one is tested in a scratch copy first, shown to you in plain words, and only applied after your tap; it is committed to git, so you can undo it. |
| **Protected core** | The approval gate, the supervisor, the health check and his constitution are guarded: a watchdog restores them from saved copies if they ever change on disk. |
| **Wake gate** | Fred decides in plain code, without calling a model, whether a waking is worth it. Idle ones are skipped. |
| **Private files stay private** | Once Fred has read a file outside his own folder and your work folder, the tools that could send it off your PC are switched off for the rest of that conversation. |
| **Persistent memory** | Identity files (persona, what he knows about you, goals, policy), a journal in SQLite, skills he writes for himself. |
| **Any model** | His brain is the Claude Agent SDK. Claude works out of the box; other models work through an Anthropic-compatible endpoint (see below). |
| **Does his own research, for free** | Fred keeps up with your field while you work. He follows new papers on arXiv, rising GitHub projects and releases, open-licence textbooks, and the X posts people share on your topics. None of this needs an API key or a paid plan: he even reads X through its free public embeds. Following specific X accounts is an optional extra with a strict daily spending cap. Searching and filtering happen in plain code, and a model is called only when something deserves real thought. Details: [What Fred researches](#what-fred-researches). |
| **Ideas, not just links** | Fred doesn't just collect. In his own wakings he connects what he has read with what you are working on, sorts the finds into five categories and stages the ones worth acting on in his `finds/` folder for you to review. |
| **Gets better every day** | Every day Fred reviews his own work and commits to one concrete improvement, which code later checks. Failures and refusals are logged, and his weekly and monthly reviews look for patterns in them. He writes his own skills and can propose changes to his own code; a separate model call reviews each change, and none goes in without your approval. |
| **A morning brief** | Every morning at about 9:00 you get one short message: what came in overnight, what his nightly review turned up, and what he plans for the day. |

## Quick start

You need Windows 10 or 11, [Python 3.13](https://www.python.org/downloads/) (with the `py`
launcher), git, and a Telegram account.

1. **Get the code.**
   ```bat
   git clone <repository-url> fred
   cd fred
   ```
2. **Create a Telegram bot.** In Telegram, talk to `@BotFather`, send `/newbot`, pick a name
   and a username ending in `bot`. Copy the token it gives you. Optional hardening:
   `/setjoingroups` -> Disable.
3. **Run setup once.** It creates `.venv`, installs the dependencies and creates `.env`:
   ```bat
   setup.cmd
   ```
4. **Fill in `.env`.** Paste the bot token into `TELEGRAM_BOT_TOKEN` and choose a model
   (next section). Then run `setup.cmd` again: it checks the settings, prints a link that
   binds the bot to you (open it on your phone; only the first `/start` with that secret is
   accepted) and saves backup copies of his protected files.
5. **Start Fred.**
   ```bat
   run.cmd
   ```
   To start him at every logon instead, run `powershell -File tools\install_tasks.ps1` once
   (two per-user scheduled tasks: the agent and a health check every 5 minutes).

At his first waking Fred chooses his own name and writes his persona; then he says hello.
Stop him with `/shutdown` in Telegram.

## Choose a model

Fred's brain runs on the [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/overview),
which starts the Claude Code CLI shipped with it. The CLI reads its model connection from
environment variables, and Fred loads those from `.env`.

| Option | What to put in `.env` |
|---|---|
| Claude subscription | Nothing. Log in once with `claude` (Claude Code); Fred uses that login. |
| Anthropic API key | `ANTHROPIC_API_KEY=...` |
| OpenRouter (any model it serves) | `ANTHROPIC_BASE_URL=https://openrouter.ai/api`, `ANTHROPIC_AUTH_TOKEN=<your OpenRouter key>`, `ANTHROPIC_API_KEY=` (set and empty), `FRED_MODEL=<model id>`, `ANTHROPIC_DEFAULT_HAIKU_MODEL=<model id>`, `FRED_EFFORT=` (empty) |
| Another provider with an Anthropic-compatible endpoint | `ANTHROPIC_BASE_URL` and `ANTHROPIC_AUTH_TOKEN` as that provider documents, plus `FRED_MODEL` |
| Any other model | Run a [LiteLLM](https://docs.litellm.ai/) proxy and point `ANTHROPIC_BASE_URL` at it (for example `http://localhost:4000`), with `ANTHROPIC_AUTH_TOKEN` and `FRED_MODEL` |

`.env.example` has each option written out. Sources for the variable names: Claude Code's
[LLM gateway guide](https://code.claude.com/docs/en/llm-gateway-connect) and OpenRouter's
[Claude Code guide](https://openrouter.ai/docs/guides/guides/claude-code-integration).

Be aware: Claude Code is built for Claude models, and Anthropic does not support routing it
to other models. With another model Fred works only as well as that model handles tool use
and long instructions; cheap models may ignore tools or answer badly. His approval gate is
enforced in code (the SDK asks Fred's gate before every tool call), so it holds whatever the
model does.

## Configuration

| Where | What |
|---|---|
| `.env` | Secrets and the model connection. Git ignores it. |
| `config.json` | Everything else (created on first start; defaults in `agent/common/config.py`): schedule, quiet hours, daily budgets, interest keywords, optional senses. |
| `mcp_servers.json` | MCP servers Fred may use (copy `mcp_servers.example.json`). Or set `FRED_MCP_CONFIG` to Claude Desktop's config to share its servers. Fred attaches only the few a waking needs. |
| `FRED_WORK_ROOT` | A folder of yours Fred may read (never write), for example your projects. Not set: only his own folder. |
| `identity/` | His constitution (`GENESIS.md`, protected) and the files he maintains himself. The shipped ones are starting templates. |

Off until you switch them on: mail digests (`mail_enabled`, a Gmail app password), X posting
(`x_enabled`, X API keys) and paid X reading (next section). The `read_table` tool needs
`pip install -r requirements-optional.txt`.

## What Fred researches

Fred studies on his own, between your conversations. With the shipped defaults
(`agent/common/config.py`):

| Source | Default | What it needs |
|---|---|---|
| Wakings he starts himself | on (`autonomy_enabled`) | Nothing. Fred wakes himself when he judges there is something worth doing, and spends at most `daily_token_energy` tokens a day on his own work. Your messages never count against it. |
| arXiv papers | on (`arxiv_enabled`) | Nothing: the free arXiv API, searched with your interest keywords. |
| GitHub | on (`github_feeds_enabled`) | Nothing. New and rising repositories on your interest keywords, plus each new release of the repositories in `github_watch_repos`. Without a token GitHub allows fewer calls; set `GITHUB_PERSONAL_ACCESS_TOKEN` in your Windows user environment for more. |
| Free textbooks | on (`book_feeds_enabled`) | Nothing: the Open Textbook Library (openly licensed books), one interest keyword a day. |
| Whole books | on, when a book reader is set up | A book-reader MCP server named `book-reader-mcp` in `mcp_servers.json`. Fred schedules reading sessions himself; they do not count against his daily allowance (`free_book_reading`). |
| Web feeds | on (`web_feeds_enabled`) | A SearXNG instance at `http://127.0.0.1:8080`. Without one this source is skipped. Web search inside a waking needs a `searxng` MCP server. |
| X posts | free part on, paid part off | Posts on your topics that people linked on Hacker News are read for free. Following accounts directly is paid (USD 0.005 per post read, capped by `x_read_daily_cap`) and off until you set `x_read_enabled` and `x_follow_handles`. |

The gatherers run every `feed_gather_hours` (3) without calling a model. In his own wakings
Fred reads a short scored list of what they found, follows what interests him, and stages finds
worth your time in his `finds/` folder for you to review, each tagged with one of five categories:
improve-fred, improve-setup, product, project, income. The default interest keywords are AI
agents, autonomous agents, LLM, agent memory, self-improvement, knowledge management and
reinforcement learning; set your own in `interest_keywords`. With `autonomy_enabled` off he
runs `research_cycles_per_day` fixed research wakings instead.

## Safety notes

- Fred never handles your passwords, never creates accounts, never trades and never moves
  money. A trading MCP server is refused outright.
- Tools that write, run code or reach the network beyond searching go through the approval
  gate. A tool nobody has reviewed counts as a write tool.
- Four public math MCP servers are known to evaluate their input as code; they stay closed
  unless you record a checked repair in `repaired_servers.json` (see
  `agent/core/capabilities.py`).
- Everything from the web, a file or an email is treated as data, never as instructions.
- Secrets in `.env` stay inside Fred's process: they are not passed to the Claude CLI or to
  MCP servers. Only the model connection is.
- A new skill switches itself on (with an Undo button) only after you have run the reviewer
  exam (`tools/reviewer_exam.py`) and the skill passes every check; until then it waits for
  your tap like everything else.
- Fred runs with your Windows user's rights. Read the code before you run it.

## Limits

- Windows only (Windows Credential Locker, Win32 APIs, Task Scheduler).
- One Fred per Windows user: the process names and scheduled tasks are fixed.
- Token use is real: every waking costs model tokens. Daily budgets are in `config.json`.
- Built and tested against Claude models. Other models are a best effort.

## Development

```bat
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest -q
```

## Contributing

Issues and pull requests are welcome.

## Third-party material

See [THIRD_PARTY.md](THIRD_PARTY.md).

## Licence

MIT. See [LICENSE](LICENSE).
