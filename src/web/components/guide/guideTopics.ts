import type { AppSection } from '../../state/storeTypes';

/**
 * Content of the Guide page: one topic per part of the app, with short steps, tips and (when there is one) the part
 * of a video that shows it. Videos are files in `resources/guide/` served by `GET /api/guide-media/<file>`; a topic
 * points at a chapter of a file with `start`/`end` seconds. To add a dedicated video later, drop the file in
 * `resources/guide/` (lower-case name, .webm or .mp4) and point the topic at it.
 */

export interface GuideVideo {
  /** File name in resources/guide */
  file: string;
  /** Chapter start and end in seconds (end = null → to the end of the file) */
  start: number;
  end: number | null;
}

export interface GuideTopic {
  id: string;
  title: string;
  /** One line under the title */
  summary: string;
  steps: string[];
  tips: string[];
  video: GuideVideo | null;
  /** Section the "Open" button goes to */
  open: AppSection | null;
}

/** The full app tour (3:50), recorded on Windows. */
export const TOUR_FILE = 'somnus-tour.webm';

const tour = (start: number, end: number | null): GuideVideo => ({ file: TOUR_FILE, start, end });

export const GUIDE_TOPICS: readonly GuideTopic[] = [
  {
    id: 'welcome',
    title: 'Welcome and first start',
    summary: 'What Somnus is, and what to do the first time you open it.',
    steps: [
      'Read the short "Before you start" notice and accept it.',
      'If a banner says Ollama is missing or offline, click it: Somnus installs or starts Ollama for you (on a Mac, install it from ollama.com).',
      'Open This PC and download a model that is rated Fast for your computer.',
      'Go to Chat and say hello, or open Code and give the agent a task.',
    ],
    tips: [
      'The sidebar has every section: Chat, Code, Reinforce, Train, Library (RAG), Clean data, Saved data, This PC and this Guide.',
      'Everything runs on your computer. Only models whose name ends in ":cloud" send your text to the internet.',
      'Light or dark: click the sun or moon at the bottom of the sidebar, next to Settings.',
    ],
    video: tour(0, 31),
    open: null,
  },
  {
    id: 'pc',
    title: 'This PC: models that fit your computer',
    summary: 'See your hardware, which models will run well, and download them with one click.',
    steps: [
      'Open This PC. It reads your graphics card, memory and free disk space.',
      'Each installed model gets a rating: Fast (fits on the graphics card), Slow (partly in normal memory), Too big, or Cloud.',
      'Under "Suggested for this PC", click Download next to a model. The progress shows on the page.',
      'Looking for something else? Type any name from the Ollama library under "Get any model" to check its size first.',
    ],
    tips: [
      'Start with a small model (3 to 5 GB). You can always add a bigger one later.',
      'For the Code agent, pick a model with the "tools" badge.',
    ],
    video: tour(31, 59),
    open: 'pc',
  },
  {
    id: 'chat',
    title: 'Chat',
    summary: 'Talk to your local models, with images and text files.',
    steps: [
      'Pick a model in the composer at the bottom.',
      'Type your message and press Enter (Shift+Enter for a new line).',
      'Use the + button to attach images (for vision models) or text files such as code, logs, CSV or Markdown, or drop them on the composer.',
      'Use the effort picker next to the model to choose how much it thinks before answering.',
    ],
    tips: [
      'You can keep typing while the model answers: your next message waits in a queue.',
      'Press Esc to stop an answer.',
    ],
    video: tour(59, 87),
    open: 'chat',
  },
  {
    id: 'library',
    title: 'Library: build RAG from your own material',
    summary: 'A local vector index of your documents, chats and datasets that Chat answers from and the Code agent can search.',
    steps: [
      'Open Library. The first time, download the small embedding model (about 270 MB).',
      'Create a collection: give it a name and add folders (text, code, PDF, Word, Excel), web pages such as API documentation, your past sessions or your datasets.',
      'Click "Create and index". Somnus reads the files and builds the index on this PC.',
      'In Chat or Code, click the Library button under the message box and tick the collection. Each answer then uses the closest passages and cites them as [1], [2].',
      'In Reinforce, pick collections under Models, then Library (RAG), when you create a run or later in its settings.',
    ],
    tips: [
      'Click "N passages from your Library" under a message to see exactly what the model was given.',
      'Update a collection after you change the files; only changed items are read again.',
      'Everything is stored on this PC. Saved data shows every collection with its size, and you can delete it there.',
      'Web pages: paste a docs address and pick "Pages under this address" to read a whole API reference. Update fetches the latest version later.',
      'Click Open on a collection to see its contents, the chats that use it, and to write instructions for how the model should use it.',
      'The "Test a question" tab shows which passages a question finds and the exact text the model gets, without asking a model.',
      'Nothing is uploaded anywhere.',
    ],
    video: tour(87, 111),
    open: 'library',
  },
  {
    id: 'clean',
    title: 'Clean data: fix messy files',
    summary: 'Drop any CSV, Excel, PDF, Word, JSON or text file and get clean tables and text back.',
    steps: [
      'Open Clean data and drop a file (or click to choose one). CSV in any encoding, xlsx, xlsb, xls, ods, PDF, docx, JSON and HTML all work.',
      'Somnus finds each table, picks the header row, removes title lines, empty rows, repeated headers and total rows, and turns numbers and dates into real values.',
      'Read the green list of fixes and the yellow things to check, such as dates that could be day/month or month/day.',
      'Download the result as Excel, CSV, JSON or text, or click "Add to Library" to use it in Chat.',
    ],
    tips: [
      'Scanned PDFs have no text layer, so there is nothing to read: run them through OCR first.',
      'The original file is not kept; only the cleaned result is stored, and you can delete it from the list.',
    ],
    video: null,
    open: 'clean',
  },
  {
    id: 'data',
    title: 'Saved data: see and delete what is stored',
    summary: 'All chats, Library collections and vectors, cleaned files, memory cards and disk space on one page.',
    steps: [
      'Open Saved data in the sidebar.',
      'Chats and sessions: search, open, or tick several and click "Delete selected".',
      'Library (RAG), Cleaned files and Memory: see each item and delete what you no longer need. Memory cards in the inbox can be kept or deleted.',
      'Disk space shows how much each kind of data takes.',
    ],
    tips: ['Deleting here cannot be undone. Deleting a Library collection never touches your original files.'],
    video: null,
    open: 'data',
  },
  {
    id: 'cloud',
    title: 'Cloud models with your own API key',
    summary: 'Use Anthropic (Claude), Azure AI Foundry, OpenAI or any OpenAI-compatible service next to your local models.',
    steps: [
      'Open Settings → Cloud models and pick a provider.',
      'Paste your own API key. For Azure AI Foundry, put your resource name in the address and list your deployment names as models.',
      'Click "Load models" or type the model names, then Save. "Test" sends one tiny message to check the key.',
      'Pick the model in any model picker: it is shown as @provider/model with "your API key".',
    ],
    tips: [
      'What you send to a cloud model leaves this PC and is billed by the provider.',
      'Somnus never chooses a paid model by itself; you always pick it.',
      'No key comes with Somnus. Keys are encrypted in the desktop app and never shown again after saving.',
    ],
    video: null,
    open: null,
  },
  {
    id: 'code',
    title: 'Code: the coding agent',
    summary: 'Point the agent at a project folder and describe what you want.',
    steps: [
      'Open Code and select a project folder.',
      'Describe the task, for example "Fix the crash when the email field is empty and add a test".',
      'The agent reads the code, plans, edits files, runs the tests or the program and fixes what fails.',
      'Approve or deny each command and file change when it asks. Click a step to see the diff or the output.',
    ],
    tips: [
      'Type / for commands such as /init (writes project notes for the agent) and @ to mention a file.',
      'The panels on the right show the task list, every change, running processes, a terminal and a browser.',
      'Keep a backup (or use Git) for projects you let the agent change.',
    ],
    video: tour(111, 119),
    open: 'code',
  },
  {
    id: 'reinforce',
    title: 'Reinforce: let it build and improve on its own',
    summary: 'Give a goal; it builds, tests, scores and improves the project round after round.',
    steps: [
      'Open Reinforce and describe the goal, or click one of the examples.',
      'Check the plan: the folder, the checks that decide the score, and the limits.',
      'Start the run. Each round builds, runs the checks and keeps the best version.',
      'Watch the score, open any round to see what changed, and stop whenever you like.',
    ],
    tips: [
      'Autopilot runs skip the approval prompts (YOLO) so they can work unattended. Only use a folder you are happy for it to change.',
      'Live runs that act on outside services start in shadow mode; only you can switch them to live.',
    ],
    video: tour(119, 157),
    open: 'reinforce',
  },
  {
    id: 'train',
    title: 'Train your own model',
    summary: 'Fine-tune a model on your own examples, with a guide that checks what your PC can do.',
    steps: [
      'Open Train and stay in the Simple view. It shows which model sizes your graphics card can train.',
      'Install the training tools when asked (a one-time download of about 5 to 10 GB into the Somnus data folder).',
      'Make a dataset: upload examples, or build them from files, web pages, your sessions or Hugging Face.',
      'Pick a base model and start training. When it finishes, the model appears in the model picker.',
    ],
    tips: [
      'Training needs a capable graphics card; on a Mac it runs on the processor and is slow.',
      'Only train on data and base models you have the right to use.',
    ],
    video: tour(157, 216),
    open: 'train',
  },
  {
    id: 'install',
    title: 'Install, update and uninstall',
    summary: 'Getting Somnus onto a PC, keeping it current and removing it.',
    steps: [
      'Run the installer. It installs for your user only and needs no administrator rights.',
      'To update, download the new installer and run it over the old version. Your data is kept.',
      'To uninstall on Windows: Settings → Apps → Somnus AI DevTool. You are asked whether to delete your data too (the default keeps it).',
      'On a Mac, drag Somnus to the Trash. Your data stays in ~/.localclaude until you delete it.',
    ],
    tips: ['Settings → About shows the version, the data folder and the licence.'],
    video: tour(216, null),
    open: null,
  },
  {
    id: 'safety',
    title: 'Safety and permissions',
    summary: 'What the agent may do without asking, and how to stay in control.',
    steps: [
      'Choose a permission mode in the composer (Shift+Tab): Ask before edits (default), Accept edits, Plan mode or Bypass permissions.',
      'When the agent asks, choose Allow once, Always allow (this session only) or Deny, and say what to do instead.',
      'Press Esc or Stop at any time; the conversation stays valid.',
    ],
    tips: [
      'Use Bypass permissions only on projects you trust and have a backup of.',
      'Commands that would format a disk, shut down the PC or kill Somnus or Ollama are always blocked.',
      'A project\'s .mcp.json programs never start until you allow them in Settings → Tools.',
      'Check important answers yourself: models make mistakes.',
    ],
    video: null,
    open: null,
  },
  {
    id: 'skills',
    title: 'Skills, knowledge and project notes',
    summary: 'Teach the agent about your programs, your PC and your projects.',
    steps: [
      'Open the book icon in a Code session to see Skills and Knowledge.',
      'Skills are step-by-step procedures for programs such as Unity, Blender, Docker or Python. Edit them like any text file.',
      'Knowledge cards are short notes the agent learned on this PC. New ones wait in "To review" until you keep them.',
      'Put notes for one project in AGENTS.md in its folder (/init writes one for you).',
    ],
    tips: ['Instructions for every project go in Settings or in ~/.localclaude/LOCALCLAUDE.md.'],
    video: null,
    open: 'code',
  },
];

/** "1:27" for 87 seconds. */
export function formatClock(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

export function guideMediaUrl(file: string): string {
  return `/api/guide-media/${encodeURIComponent(file)}`;
}
