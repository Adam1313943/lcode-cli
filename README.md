# lcode

A tiny, single-file coding-assistant CLI for **local** LLMs. It gives a model running on
[Ollama](https://ollama.com) a Claude-Code-style tool-calling loop — read files, grep, edit, run
shell commands — with a lean prompt, a fixed context window, and tight control over tokens.

It is built for small local models (7B–30B class) on modest hardware, where every token of context
and every second of prompt processing matters. No framework and **no required dependencies** — just
the Python standard library and one file. (One *optional* dependency, `prompt_toolkit`, upgrades the
interactive prompt to a Claude-Code-style multi-line editor; without it, lcode falls back to a plain
`readline` prompt and still works.)

```
$ lcode -p "find and fix the failing test"
lcode 0.4 · qwen3:30b · think=low · ctx=32768 · /path/to/project
  ● grep(pattern='def test_', file_glob='*.py')
  ● read_file(path='test_math.py')
  ● edit_file(path='math.py')
  ● run_shell(command='python3 -m pytest -q')
  $ python3 -m pytest -q
Fixed the off-by-one in round_half_up(); all 12 tests pass.
  [1840 in / 210 out · 38.5 tok/s · context 6% · 7s]
```

## Why

Running a full agent harness against a local model is often painful: the base system prompt alone
can be many thousands of tokens, context fills quickly, and long prompt-reprocessing stalls hurt.
lcode keeps the overhead minimal so a small model can actually get work done:

- **Lean system prompt** — a few hundred tokens, not thousands.
- **Fixed context** (`--ctx`) so the model is loaded once and stays on the GPU.
- **No thinking replay** — reasoning tokens are shown but never fed back, saving context.
- **Truncated tool output** and **history compaction** to stay under the window.
- **Visible token usage** after every call, so you can see exactly what you're spending.

## Features

- **Tools:** `read_file`, `list_files`, `grep`, `edit_file`, `write_file`, `run_shell`,
  `run_shell_to_file`, plus optional `web_search` / `web_fetch` (with `--web`).
- **Safety by default:**
  - Every file path is confined to the project root (symlink-resolved).
  - `run_shell` refuses to write files through the shell (heredocs, `>` redirection, `tee`,
    `sed -i`) and points the model at `write_file` / `edit_file` so you see and approve the content.
  - Writes and commands prompt for approval (`y`/`N`/`a` = allow all), unless `--yolo`.
  - Optional `--sandbox` runs shell commands under macOS `sandbox-exec`: no network, writes only
    to the project and temp dirs.
  - `web_fetch` refuses local/intranet addresses (so the model can't reach your router or Ollama).
- **Evidence discipline:** the prompt requires every claim to come with a reproducing command, and
  the `/verify` command makes the model adversarially re-check its own conclusions.
- **`findings.md` as long-term memory:** findings written to `findings.md` are pinned after the
  system prompt and survive history compaction.
- **`LCODE.md` project notes:** if present in the project root, it's appended to the system prompt.
- **Two modes:** an interactive REPL, or one-shot `-p "..."`.
- **Claude-Code-style editing** (interactive REPL, needs `prompt_toolkit`): multi-line input
  (`Enter` sends, `Alt+Enter` adds a newline), `↑`/`↓` history, `Tab` command completion, and a
  status bar showing the model and context use. Pasting multi-line text is handled safely.
- **Persistent sessions:** every turn is saved under `~/.local/share/lcode/sessions/`; `/resume`
  lists and reloads a past conversation, and `/export [path]` writes it to Markdown.
- **Optional remote-terminal bridge** for a web/mobile UI (DevilShell / Claude Web); off unless
  opted in via environment variables — see [Remote-terminal integration](#remote-terminal-integration-devilshell--claude-web).

## Requirements

- Python 3.8+ (standard library only for the core; `prompt_toolkit` optional for the rich editor).
- [Ollama](https://ollama.com) running locally, with a model that supports tool calling
  (e.g. `qwen3`, `llama3.1`, `mistral-nemo`, …).

For the Claude-Code-style multi-line editor, install `prompt_toolkit` — ideally in a dedicated venv
so it stays available even when lcode is run under `python3 -I` (isolated mode, which ignores
user/`PYTHONPATH` site-packages):

```sh
python3 -m venv ~/.local/share/lcode/venv
~/.local/share/lcode/venv/bin/pip install prompt_toolkit
# then run lcode with that interpreter, e.g. ~/.local/share/lcode/venv/bin/python3 -I lcode.py
```

Without it, the interactive prompt falls back to plain `readline` (single line + `\`-continuation).

## Install

It's a single file. Drop it on your `PATH`:

```sh
curl -o ~/.local/bin/lcode https://raw.githubusercontent.com/Adam1313943/lcode-cli/main/lcode.py
chmod +x ~/.local/bin/lcode
```

Or clone and symlink:

```sh
git clone https://github.com/Adam1313943/lcode-cli.git
ln -s "$PWD/lcode-cli/lcode.py" ~/.local/bin/lcode
```

## Usage

```sh
# Interactive, working on the current folder
lcode

# One-shot: run a request and exit
lcode -p "add type hints to utils.py and run the tests"

# Pick a model and context size
lcode --model qwen3:30b --ctx 49152 --think low

# Enable web search/fetch (asks before each network call)
lcode --web

# Throwaway folder, no approval prompts
lcode --yolo --sandbox
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `-p, --prompt` | — | One-shot mode: run this request and exit. |
| `--model` | `qwen3.8:27b` | Ollama model name (or set `LCODE_MODEL`). |
| `--host` | `http://localhost:11434` | Ollama host (or set `OLLAMA_HOST_URL`). |
| `--think` | `low` | Thinking effort: `false` / `low` / `medium` / `xhigh`. |
| `--ctx` | `32768` | Context length (`num_ctx`). |
| `--max-out` | `16384` | Max output tokens, including thinking. |
| `--dir` | cwd | Project root. |
| `--yolo` | off | Never ask before writing files or running commands. |
| `--sandbox` | off | Run `run_shell` under macOS `sandbox-exec`. |
| `--show-thinking` | off | Stream thinking content live. |
| `--web` | off | Enable `web_search` (DuckDuckGo) and `web_fetch`. |

### Interactive commands

```
/think false|low|medium|xhigh   switch thinking effort
/model [name]                   show models / switch the active Ollama model
/clear                          clear the conversation (keep the system prompt)
/compact                        compact history now
/verify                         adversarially re-check the last conclusions, dropping unsupported claims
/tokens                         show token stats
/export [path]                  write the conversation to a Markdown file
/resume                         list saved sessions and reload one
/exit                           quit (Ctrl-D also works)
```

In the editor, `Enter` sends and `Alt+Enter` inserts a newline; `↑`/`↓` recall history and `Tab`
completes a leading `/command`. Press `Ctrl-C` to cancel the current line; press it while a response
is running to interrupt it, and `Ctrl-D` to quit.

### Project notes: `LCODE.md`

Drop an `LCODE.md` in your project root and it is appended to the system prompt on every run — a
place for repo-specific conventions, build/test commands, or task instructions. Keep it short
(it's truncated at ~6000 chars).

## Remote-terminal integration (DevilShell / Claude Web)

lcode has an optional bridge so a remote-terminal UI — such as
[DevilShell](https://relay.momosoft.one) / "Claude Web" — can show the live conversation and push a
notification when a turn finishes or lcode is waiting for you. **It is completely inert unless three
environment variables are set**, so a normal local run never touches the network for this.

Set these in the terminal that launches lcode (either the `CLAUDE_WEB_*` or the `DEVILSHELL_*` name
works; the host UI normally sets them for you):

| Variable | Purpose |
|----------|---------|
| `CLAUDE_WEB_SESSION_ID` / `DEVILSHELL_SESSION_ID` | the UI's id for this terminal session |
| `CLAUDE_WEB_NOTIFY_URL` / `DEVILSHELL_NOTIFY_URL` | where to POST events (expected to be **local**) |
| `CLAUDE_WEB_HOOK_SECRET` / `CLAUDE_WEB_HOOK_ID` / `DEVILSHELL_HOOK_SECRET` / `DEVILSHELL_HOOK_ID` | shared secret, sent as a request header |

When all three are present, lcode:

- **writes a JSONL transcript** next to the session file
  (`~/.local/share/lcode/sessions/<id>.jsonl`, one event per line: user / assistant / tool / result
  / busy / compact) for the UI to render; and
- **POSTs a small notification** to the notify URL on three events — `start` (session opened or
  resumed), `stop` (a turn finished), and `notification` (waiting for a y/N approval or input).

**Privacy:** the POST body carries only `{sessionId, event, tool, transcript, cwd, pid}` — i.e. the
transcript's local *file path*, never the conversation text; the transcript itself stays on disk.
The notify URL is treated as local (the proxy is bypassed), the secret is read from the environment
(nothing is hard-coded), and every send happens on a background thread and fails silently, so the
bridge can never slow down or break lcode. In a remote/SSH terminal it also sets
`PROMPT_TOOLKIT_NO_CPR=1` to avoid a cursor-position echo that could corrupt a y/N answer.

## Tests

Fully offline — a fake Ollama server and fixtures, no real model needed:

```sh
python3 -I test_lcode.py
```

## Notes & limitations

- The `--sandbox` option is macOS-only (it uses `sandbox-exec`). Everything else is cross-platform,
  though it has mainly been used on macOS.
- `web_search` scrapes DuckDuckGo's HTML endpoint, which is unofficial and may change.
- This is a small personal tool, shared in case it's useful. It is not affiliated with Anthropic;
  "Claude-Code-style" just describes the tool-loop design it's inspired by.

## License

[MIT](LICENSE)
