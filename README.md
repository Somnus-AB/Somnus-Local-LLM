# Somnus AI DevTool

A free desktop app for working with AI models that run **on your own computer**. Chat, let an agent write and test
code, build a searchable library from your own documents and web pages, clean messy data files and train your own
models. Your chats, code and files stay on your PC.

**[Download for Windows](https://github.com/Somnus-AB/Somnus-Local-LLM/releases/latest)**: get
`Somnus-AI-DevTool-Setup-<version>.exe` under **Assets**.

![Somnus Chat: ask anything, think locally, stay private](docs/images/chat-dark.png)

---

## What it does

| Tab | What it does |
|---|---|
| **Chat** | Chat with local models: markdown, visible "thinking", images (vision models) and file attachments. |
| **Code** | A coding agent. Point it at a project folder and describe a task: it reads the code, edits files, runs commands and tests, and keeps going until the job is done. It asks before doing anything risky. |
| **Reinforce** | Give it a goal; it builds, tests, scores and improves the project over many rounds on its own. |
| **Train** | Fine-tune your own model on your own data, with a guide that checks what your PC can handle. |
| **Library (RAG)** | A local, searchable library of your documents (PDF, Word, Excel, text, code), web pages such as API documentation, past chats and datasets. Connect it in Chat, Code or Reinforce and the answers use and cite your material. |
| **Clean data** | Drop a messy file (CSV, Excel, PDF, Word, JSON) and get clean tables and text back. |
| **Saved data** | Everything Somnus keeps on this PC on one page, with sizes and delete buttons. |
| **This PC** | Shows your hardware, which models run well on it, and installs Ollama and models with one click. |
| **Guide** | How every part works, with short videos that play offline. |

Optional: you can add your own API key for a cloud provider (Anthropic, OpenAI, Azure and others) in Settings. Nothing
is sent anywhere unless you choose such a model.

## Screenshots

**Code**: describe a task, and the agent reads your project, makes the change, runs it and checks its own work.

![Code: the coding agent](docs/images/code-dark.png)

**Reinforce**: set a goal; it plans, builds, tests and learns over many rounds on its own.

![Reinforce: set a goal and let it improve the project](docs/images/reinforce-dark.png)

**Library (RAG)**: turn folders, web pages such as API docs, chats and datasets into a local library the models can
search and cite.

![Library: build RAG from your own material](docs/images/library-dark.png)

**Guide**: every part explained step by step, with short videos that play offline.

![Guide with offline videos](docs/images/guide-dark.png)

**Light or dark**: one click on the sun or moon at the bottom of the sidebar.

![Code in light mode](docs/images/code-light.png)

## Install (Windows 10 or 11, 64-bit)

1. Download `Somnus-AI-DevTool-Setup-<version>.exe` from
   [the latest release](https://github.com/Somnus-AB/Somnus-Local-LLM/releases/latest).
2. Run it. If Windows says **"Windows protected your PC"**, click **More info → Run anyway**. The installer is not
   code-signed yet; only do this for a file you downloaded from this page.
3. Accept the licence agreement. Setup installs for your user account only (no administrator rights needed) and
   creates Start menu and desktop shortcuts.
4. Start Somnus. If [Ollama](https://ollama.com) (the program that runs the models) is missing, Somnus offers to
   install it.
5. Open **This PC** and download a model that is rated **Fast** for your computer, then go to **Chat**.

| | Minimum | Better |
|---|---|---|
| Memory (RAM) | 8 GB | 32 GB or more |
| Graphics card | not required (models run slowly on the processor) | NVIDIA or AMD with 8 GB or more |
| Free disk space | 10 GB (app and one small model) | 50 GB or more for several models or training |

The download is about 175 MB and the installed app about 460 MB. Models are downloaded separately (usually 2–20 GB
each).

## Your data

Somnus does not collect anything and sends nothing to its authors. Everything it saves stays in
`C:\Users\<you>\.localclaude` and is listed on the **Saved data** page. Models are stored by Ollama.

## Be careful

Somnus can run commands, change and delete files and control its own browser on your computer. Read the prompts
before you approve them, keep backups of anything important, and check what the models produce. They make mistakes.

## Source code

This repository holds the complete source code of Somnus, so you can see exactly what it does before you run it,
and build the installer yourself: see [docs/DEVELOPING.md](docs/DEVELOPING.md). It is built with Electron, Node.js,
React and TypeScript; the training and live tools use Python.

The code is published for transparency. It is **not open source**: you may read it and build it for your own use,
but you may not sell it, redistribute it, publish changed versions or reuse the code in other products. See
[Licence](#licence). Issues and pull requests are not monitored, and there is no support.

## More

- [User guide](GUIDE.md): every tab, settings, troubleshooting and uninstall.
- [Changes per version](CHANGELOG.md).

## Licence

Somnus AI DevTool is **free to download and use**, for personal or business use, under its
[licence agreement](resources/legal/EULA.txt) (also shown during installation). In short:

- It is provided **as is, without warranty and without support**. You use it at your own risk and are responsible for
  how you use it and for what it does on your computer. Its authors are not liable for damage, loss or misuse.
- You may read the source code and build it for your own use. You may **not** sell it, redistribute it (in original
  or changed form), or use its code in other software. Copyright stays with the Somnus AI DevTool authors.
- It does not collect or send any data to its authors.
- It is independent and not made or endorsed by Ollama, Anthropic, Microsoft or OpenAI. Open-source components keep
  their own licences: [THIRD-PARTY-NOTICES.txt](resources/legal/THIRD-PARTY-NOTICES.txt). Models you download are
  covered by their own licences.
