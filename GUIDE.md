# Somnus AI DevTool: user guide

Somnus is a desktop app for working with AI models that run **on your own computer**. It uses
[Ollama](https://ollama.com) to run the models, so your chats, code and files stay on your PC.

What you can do with it:

| Tab | What it does |
|---|---|
| **Chat** | A normal chat with markdown, visible "thinking", images (for vision models) and text-file attachments. |
| **Code** | An AI coding agent. Point it at a project folder and describe a task: it reads the code, edits files, runs commands and tests, reads the errors and keeps going until the job is done. It asks before doing anything risky. |
| **Reinforce** | Give it a goal ("build a snake game"); it builds, tests and improves the project over many rounds on its own. |
| **Train** | Fine-tune your own model on your own data, with a step-by-step guide that checks what your PC can handle. |
| **Library (RAG)** | RAG builder: a local vector database of your documents (PDF, Word, Excel, text, code), chats and datasets. Connect it to a chat and answers use and cite your own material. |
| **Clean data** | Drop any messy file (CSV in any encoding, Excel, PDF, Word, JSON) and get clean tables and text back, as Excel, CSV, JSON or text. |
| **Saved data** | One page with everything Somnus keeps: chats and sessions, Library collections and their vectors, cleaned files, memory cards and disk space, with delete buttons. |
| **This PC** | Shows your hardware, which models will run well on it, and installs Ollama and models with one click. |
| **Guide** | How every part works, step by step, with short videos that play offline. |

> **Important.** Somnus can run commands, change and delete files and control a browser on your computer. Read
> [Safety](#safety) before you let it work on its own, and keep backups of anything important.

---

## Contents

- [Install](#install)
- [First start](#first-start)
- [Choosing a model](#choosing-a-model)
- [Chat](#chat)
- [Code: the coding agent](#code-the-coding-agent)
- [Permission modes](#permission-modes)
- [Reinforce](#reinforce)
- [Train your own model](#train-your-own-model)
- [Library](#library)
- [Clean data](#clean-data)
- [Saved data](#saved-data)
- [Cloud models with your own API key](#cloud-models-with-your-own-api-key)
- [Skills and Knowledge](#skills-and-knowledge)
- [Project instructions](#project-instructions)
- [MCP servers](#mcp-servers)
- [Settings, shortcuts and commands](#settings-shortcuts-and-commands)
- [Where your data is stored](#where-your-data-is-stored)
- [Safety](#safety)
- [Uninstall](#uninstall)
- [Troubleshooting](#troubleshooting)
- [Licence](#licence)

---

## Install

**Windows 10 or 11 (64-bit):** download `Somnus-AI-DevTool-Setup-<version>.exe` from [Releases](https://github.com/Somnus-AB/Somnus-Local-LLM/releases/latest) and run it. Setup installs for your
user account only (no administrator rights), shows the licence agreement, and creates Start menu and desktop
shortcuts.

**macOS:** not released yet.

What your PC needs:

| | Minimum | Better |
|---|---|---|
| Memory (RAM) | 8 GB | 32 GB or more |
| Graphics card | not required (models then run on the processor, slowly) | NVIDIA or AMD with 8 GB+ |
| Free disk space | 10 GB (app + one small model) | 50 GB+ if you want several models or to train |
| Ollama | installed by Somnus on Windows if missing | |

You don't need Node.js, Python or a compiler. The training tools are downloaded only if you use the Train tab.

## First start

1. Read and accept the short **Before you start** notice.
2. If Ollama is missing or not running, a banner offers to install or start it.
3. Open **This PC**. It shows your graphics card, memory and free disk, and recommends models that fit. Click
   **Download** next to one. Small models (about 3–5 GB) take a few minutes.
4. Go to **Chat** and say hello, or open **Code**, pick a project folder and describe a task.

Not sure where to start? Open **Guide** in the sidebar: every section is explained in a few steps with a short
video.

## Choosing a model

**This PC** rates every model for your hardware:

- **Fast**: fits entirely on the graphics card.
- **Slow**: part of it runs from normal memory. It works, but it's slower.
- **Too big**: won't run well on this PC.
- **Cloud**: runs on ollama.com, not on your PC (your prompts are sent there).

You can also type any model name from the [Ollama library](https://ollama.com/library) to check its size and
download it.

Badges in the model picker show what a model can do: **tools** (needed for the Code agent), **thinking** (reasons
before answering), **vision** (understands images) and **cloud**. For Code, pick a model with the *tools* badge;
bigger models are more reliable agents.

## Chat

Type a message and press `Enter` (`Shift+Enter` for a new line). You can attach images (vision models) and text
files such as code, logs, CSV or Markdown. Attached files are sent to the model with your message. Messages you send
while the model is busy are queued.

To answer from your own documents, click **Library** under the message box and tick one or more Library collections.
Each message then gets the closest passages from them, the answer cites them as [1], [2], and "N passages from your
Library" under your message shows exactly what the model was given.

## Code: the coding agent

1. Switch to **Code** and choose a project folder. The agent works inside it.
2. Describe the task, for example *"The login form crashes when the email is empty. Find and fix it, and add a
   test."*
3. The agent explores the project, plans with a todo list, makes changes, **checks them** (build, tests or running
   the program), fixes what fails and finishes with a summary.

Each step shows up as a card (*Read `src/app.ts`*, *Edited `src/app.ts` +3 −1*, *Ran `npm test`*). Click a card to
see the diff or output. The panels on the right show the **Tasks** list, every file **Change**, background
**Processes** (dev servers, with Stop buttons), a **Terminal** and a **Browser** the agent can use to check web
pages.

Press **Esc** or click **Stop** to stop the agent at any time. If it reaches its step limit it pauses; send
"continue" to let it go on.

## Permission modes

Pick the mode in the composer or press `Shift+Tab`.

| Mode | Runs without asking | Asks first |
|---|---|---|
| **Ask before edits** (default) | Reading and searching the project, requests to local servers | File edits, commands, requests to other websites |
| **Accept edits** | The above, plus file edits inside the project | Commands, requests to other websites |
| **Plan mode** | Only reading. The agent ends with a plan and changes nothing | Edits and commands are refused |
| **Bypass permissions** | **Everything** | Nothing |

A prompt lets you **Allow once**, **Always allow** (this session only) or **Deny**, and tell the agent what to do
instead. Commands that could wreck the PC (formatting a disk, shutting down, killing Somnus or Ollama) are blocked in
every mode.

Use **Bypass permissions** only for projects you trust, in a folder you have a backup of.

## Reinforce

Reinforce runs a goal on its own: it drafts a plan, builds the project, checks the result with tests or a score,
and improves it round after round until it reaches the target or you stop it. Because it runs unattended, **autopilot
runs skip the permission prompts** (shown as YOLO). Start runs only in a project folder you are happy for it to
change, and keep a backup.

## Train your own model

The **Train** tab fine-tunes a model on your own examples (LoRA). The **Simple** view walks you through it:

1. **Check your PC.** The guide shows which model sizes your graphics card can train and how long it will take.
2. **Install the training tools.** About 5–10 GB is downloaded (Python, PyTorch and friends) into Somnus's data
   folder. Nothing is installed system-wide.
3. **Make a dataset.** Upload chat examples (JSONL), write them by hand, or build them from a folder of files, web
   pages, your past Somnus sessions, public datasets on Hugging Face, or examples a bigger "teacher" model writes.
4. **Train.** Pick a base model and start. You can watch the progress and stop at any time.
5. **Use it.** The finished model is added to Ollama and shows up in the model picker.

Training needs a capable graphics card (NVIDIA, or AMD on supported setups). You are responsible for having the right to use the data and the base model you train on.

## Library

The **Library** is the RAG builder: it turns your own material into a local vector database on this PC. A collection
can hold folders (text and code files up to 1 MB, PDF, Word and Excel files up to 50 MB; tables are read row by row
as "Column: value" records), your Somnus chats and sessions, and your training datasets. It uses the small
`nomic-embed-text` model (about 270 MB, downloaded once). Click **Update** after the files change; only changed items
are read again.

**Web pages.** Paste the address of a documentation page, an API reference or a guide and choose how much to read:
*this page only*, *pages under this address* (for example everything under `/docs/api/`) or *the whole site*, up to a
page limit. Somnus reads the pages as clean text (headings, code examples and tables kept; menus, footers and scripts
dropped), one page at a time, following the site's `robots.txt` and the site's sitemap. It reads OpenAPI / Swagger
files (`openapi.json`) as one section per endpoint, and PDFs and plain-text pages too. Pages that need a login, or only
show their text after JavaScript runs, cannot be read; the collection then says so and suggests a plain version
(`/llms.txt`, an OpenAPI file or the docs on GitHub). **Update** reads the pages again and embeds only the ones that
changed. You can also add a web address to an existing collection from its **Overview**. A Code session can then look
up the API while it writes code (`search_library`).

Connect it where you work:

- **Chat** and **Code**: click the **Library** button under the message box and tick one or more collections.
- **Reinforce**: pick collections under **Models → Library (RAG)** when you create a run, or later in the run's
  settings (it applies from the next iteration). The builder and the run's operator then get the closest passages.

Once collections are connected, the `search_library` tool searches only those; with none connected it searches the
whole Library. Everything stays on this PC, and **Saved data** lists every collection with its size.

Click **Open** on a collection to see and manage it:

- **Overview**: number of items, pieces (vectors), vector size, size on disk, its sources (remove one with ×), and
  the chats that use it. Connect an existing chat, disconnect one, or start a **New chat with this collection**.
- **How the model uses it**: instructions sent with every passage from this collection, for example "These are the
  2024 sales exports. Amounts are in SEK. Answer only from them." Ready-made choices are one click away. Small local
  models follow short, direct sentences best.
- **Test a question**: shows which passages a question finds and the exact text the model receives. Nothing is sent
  to a model.
- **Contents**: every indexed file, session or dataset example; click one to read its pieces.

Deleting a collection removes its index and vectors; your original files are never touched.

## Clean data

**Clean data** reads messy files and gives back clean tables and text. Drop a file on the page or click to choose
one (up to 100 MB):

| File | What is read |
|---|---|
| CSV, TSV, TXT, DAT, PRN | Any encoding (UTF-8, UTF-16, Windows-1252); the separator (comma, semicolon, tab or pipe) is detected; space-aligned report columns are split |
| Excel `.xlsx` `.xlsm` `.xlsb` `.xls`, `.ods` | Every sheet; several tables on one sheet are split apart; hidden sheets are noted |
| PDF | Text by page; tables are rebuilt from the text positions. Scanned PDFs have no text to read (run OCR first) |
| Word `.docx` | Paragraphs and tables |
| JSON, JSONL, HTML, XML | Records become tables; HTML tables become tables |

What it fixes: title lines above a table, the header row (and two-row headers), empty rows and columns, repeated
header rows, total rows, duplicate rows, extra spaces and hidden characters, "N/A"/"-"/Excel errors, numbers written
as text (`1.234,50`, `$1,200`, `(500)`, `12%`), dates in any common format (written as `YYYY-MM-DD`; the day/month
order is worked out per column), garbled characters such as `Ã©`, and in text: page headers and footers, page
numbers, hyphenated and broken lines. Each table lists what was changed and what you should check.

Download the result as **Excel** (one sheet per table, real dates), **CSV** (UTF-8, opens in Excel), **JSON** or
**Text**, or click **Add to Library** to make it searchable and usable in Chat. The original file is not kept.

## Saved data

**Saved data** (in the sidebar) shows everything Somnus keeps on this PC, in one place:

- **Chats and sessions**: search, filter Chat or Code, see the model and connected Library collections, open a chat,
  or select several and delete them.
- **Library (RAG)**: every collection with items, vectors, size, how many chats use it and whether it has
  instructions. Delete removes the index and vectors.
- **Cleaned files**: results from Clean data.
- **Memory**: the knowledge cards the models learned (and the inbox of new ones). Keep or delete each card.
- **Disk space**: how much each kind of data takes in the data folder.

Deleting here cannot be undone.

## Cloud models with your own API key

Somnus runs local models by default. If you have an API key for **Anthropic (Claude)**, **Azure AI Foundry**,
**OpenAI** or any OpenAI-compatible service, add it in **Settings → Cloud models**. No key ships with the app.

1. Pick a provider and paste your key. For Azure AI Foundry, replace `YOUR-RESOURCE` in the address with your
   resource name and list your **deployment names** as the models.
2. Click **Load models** (or type the model names), then **Save**. **Test** sends one tiny message to check the key.
3. The models appear in every model picker as `@provider/model` with "your API key" next to them.

Good to know:

- Messages, attached files, Library passages and tool results sent to a cloud model leave your PC and are handled
  and billed by that provider under its terms.
- Somnus never picks a paid model on its own: not as the default, not as a fallback, not for training.
- In the desktop app the key is encrypted with the operating system's key store. When Somnus runs from source with
  plain Node it is stored as plain text in `providers.json`, and the settings page says so.
- Keys are never shown again after saving; only the last four characters are.
- "Thinking" output is not shown for cloud models.

## Skills and Knowledge

Local models know less than big cloud models about the programs on your PC. Somnus helps in two ways (the book icon
in a Code session):

- **Skills** are step-by-step procedures for programs such as Unity, Blender, Houdini, Unreal Engine, Docker,
  VS Code, Python and Node, plus general methods (debugging, exploring a codebase, figuring out an unknown tool).
  Installed programs are detected automatically. Skills are Markdown files in `~/.localclaude/skills/` that you can
  edit.
- **Knowledge** is what the agent learned on this PC: short notes (a path, a command that worked, an error and its
  fix). New notes go to a **To review** inbox first; nothing is used until you keep it.

## Project instructions

Somnus reads `AGENTS.md`, `CLAUDE.md` or `LOCALCLAUDE.md` from the root of your project and gives it to the agent at
the start of every session. Type **`/init`** to have the agent write `AGENTS.md` for you. Instructions for all
projects go in `~/.localclaude/LOCALCLAUDE.md` or in **Settings**.

## MCP servers

If a project contains a `.mcp.json` (the format other coding tools use too), its MCP servers can give the agent
extra tools. **These are programs that run on your PC**, so Somnus never starts them until you allow them:
open **Settings → Tools**, check the listed commands and click **Allow and start**. If the file changes later, you
are asked again. Tools a server marks as read-only run without a prompt; the others ask the first time.

## Settings, shortcuts and commands

| Keys | Action |
|---|---|
| `Enter` / `Shift+Enter` | Send / new line |
| `Esc` | Stop the running response |
| `Shift+Tab` | Cycle permission modes (Code) |
| `/` | Slash commands: `/clear`, `/compact`, `/model`, `/effort`, `/mode`, `/init`, `/settings`, `/help` |
| `@` | Mention a file or folder of the project (Code) |
| `Ctrl+N` | New chat or session |
| `Ctrl+B` | Show or hide the sidebar |
| `Ctrl+,` | Settings |

**Light or dark mode:** click the sun or moon at the bottom of the sidebar, next to the Settings gear. **Settings →
Appearance** also has *System*, which follows Windows.

The **effort picker** next to the model sets how much the model thinks, the **context window** (how much text it
can see at once; bigger needs more memory) and the temperature. When the conversation fills 80% of the window,
Somnus summarises older messages automatically (`/compact` does it by hand).

## Where your data is stored

Everything Somnus saves is in **`~/.localclaude`** (on Windows `C:\Users\<you>\.localclaude`): settings, sessions,
skills, knowledge, Library indexes, datasets, training tools and trained models. **Settings → About** shows the
folder and opens it. Models are stored by Ollama, not by Somnus.

To keep the data somewhere else, set the environment variable `LOCALCLAUDE_DATA_DIR` before starting Somnus.

## Safety

Somnus is powerful. Please keep these in mind:

- **It acts on your computer.** It can run commands, create, change and delete files, take screenshots and control
  its own browser. Review prompts before you approve them, and keep backups.
- **Models make mistakes.** Check important output. Answers are not legal, medical or financial advice.
- **Cloud models send data away.** Models whose name ends in `:cloud` run on ollama.com, and models named
  `@provider/…` run at the provider of your own API key, which bills you for them.
- **Untrusted projects.** Don't run the agent in *Bypass* mode on code you don't trust. A project's `.mcp.json`
  programs need your approval first.

How the app protects itself:

- The built-in server listens only on `127.0.0.1`, so other computers on your network can't reach it.
- Only the Somnus window itself can talk to it: web pages, other local web servers and the agent's own tools are
  refused.
- The desktop window is sandboxed, and links open in your normal browser.
- The Ollama installer is checked for Ollama's digital signature before it runs.

## Uninstall

**Windows:** Settings → Apps → *Somnus AI DevTool* → Uninstall. You are asked whether to delete your Somnus data too
(the default is No, which keeps `~/.localclaude` for a later reinstall). Ollama and its models are a separate
program; remove them from Apps if you want.

## Troubleshooting

**"Ollama offline".** Start Ollama from the Start menu (its icon appears in the system tray), or use the button in
the banner. If Ollama runs at another address, set it in **Settings → Ollama URL** and click **Test**.

**The model list is empty.** Download a model on **This PC**.

**The first answer takes a long time.** Ollama is loading the model into memory; big models can take a minute.
It stays loaded for a while afterwards (**Settings → Keep alive**).

**Answers are very slow or the model runs out of memory.** Pick a model rated **Fast** on This PC, lower the
context window in the effort picker, or close other programs that use the graphics card.

**The agent doesn't use its tools.** The model probably has no *tools* badge. Pick one that does.

**The agent repeats itself or stops early.** Tell it what to do next (or just "continue"), or switch to a bigger
model.

**Windows says "Windows protected your PC".** The installer is not code-signed yet. Click **More info → Run
anyway** only if you downloaded it from the official download page.

## Licence

Somnus AI DevTool is a free tool, free to use under its [licence agreement](resources/legal/EULA.txt) (also in
Settings → About). Its source code is published so anyone can see what it does, but it is not open source: you
may not sell it, redistribute it or reuse its code. It is provided **as is, without warranty and without support**; you use it at your own risk and
are responsible for how you use it, and its authors are not liable for misuse, damage or loss. Somnus does not collect
or send any data to its authors. It is independent and not made or endorsed by Ollama, Anthropic, Microsoft or
OpenAI. Open-source components keep their own licences, listed in
[THIRD-PARTY-NOTICES.txt](resources/legal/THIRD-PARTY-NOTICES.txt). AI models you download are covered by their
own licences.

Developers: see [docs/DEVELOPING.md](docs/DEVELOPING.md) to build from source and
[docs/RELEASING.md](docs/RELEASING.md) to make a release.
