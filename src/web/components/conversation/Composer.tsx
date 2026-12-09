import {
  memo,
  useCallback,
  useEffect,
  useImperativeHandle,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type ClipboardEvent,
  type KeyboardEvent,
  type Ref,
} from 'react';
import { ArrowUp, CornerDownLeft, Eye, FileText, Plus, Square, TriangleAlert, X } from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import type { FileAttachment, FileSuggestion, ImageAttachment, Mode, Session } from '../../../shared/protocol';
import {
  FORCE_STOP_AFTER_MS,
  selectCurrentSettings,
  selectCurrentWorkspace,
  selectModel,
  useApp,
} from '../../state/store';
import { formatBytes } from '../../lib/format';
import { ContextMeter } from './ContextMeter';
import { canAttachImages } from './imagePolicy';
import { onComposerAttach } from '../../state/devtoolsStore';
import { EffortPicker } from './EffortPicker';
import { LibraryPicker } from './LibraryPicker';
import { MentionMenu } from './MentionMenu';
import { ModelPicker } from './ModelPicker';
import { PERMISSION_MODE_META, PermissionModePicker } from './PermissionModePicker';
import { HelpDialog, SlashMenu } from './SlashMenu';
import {
  DIRECT_IMAGE_TYPES,
  INIT_PROMPT,
  MAX_IMAGES,
  MAX_IMAGE_BYTES,
  MAX_TEXT_FILES,
  MAX_TEXT_FILE_BYTES,
  MAX_TEXT_FILE_CHARS,
  TEXT_FILE_ACCEPT,
  applyMention,
  checkImageAddition,
  draftKeyFor,
  effortLabel,
  filterSlashCommands,
  findModelByQuery,
  getMentionAtCaret,
  getSlashQuery,
  isTextFile,
  looksBinaryText,
  nextPermissionMode,
  parseEffortArg,
  parsePermissionModeArg,
  parseSlashCommand,
  shortModelName,
  stripDataUrl,
  type SlashCommandDef,
  type SlashCommandName,
} from './composerLogic';
import { afterPaint, type MenuHandle } from './useMenuNavigation';

export interface ComposerHandle {
  focus(): void;
  /** Replace the draft text (e.g. from a suggestion chip) and focus the input with the caret at the end */
  setText(text: string): void;
  /** Attach images (paste/drop from outside the composer) */
  addFiles(files: File[]): void;
}

export interface ComposerProps {
  session: Session | null;
  mode: Mode;
  /** hero = large card on the empty screen; dock = bottom of a conversation */
  variant: 'hero' | 'dock';
  /** Hidden while a permission/question prompt is shown — the draft is kept */
  hidden?: boolean;
  handleRef?: Ref<ComposerHandle>;
}

// ───────────────────────────── drafts (survive unmounts & session switches) ─────────────────────────────

interface Draft {
  text: string;
  images: ImageAttachment[];
  files?: FileAttachment[];
}

const drafts = new Map<string, Draft>();

function writeDraft(key: string, patch: Partial<Draft>) {
  const current = drafts.get(key) ?? { text: '', images: [] };
  const next: Draft = { ...current, ...patch };
  if (!next.text && next.images.length === 0 && !next.files?.length) drafts.delete(key);
  else drafts.set(key, next);
}

// ───────────────────────────── image reading ─────────────────────────────

function readAsDataUrl(file: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () =>
      typeof reader.result === 'string' ? resolve(reader.result) : reject(new Error('Unexpected file reader result'));
    reader.onerror = () => reject(reader.error ?? new Error('Could not read the file'));
    reader.readAsDataURL(file);
  });
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('The image could not be decoded'));
    img.src = src;
  });
}

let pastedCounter = 0;

function attachmentName(file: File, forceExt?: string): string {
  const generic = !file.name || /^image\.(png|jpe?g|gif|webp|bmp)$/i.test(file.name);
  let name = generic ? `pasted-image-${++pastedCounter}.png` : file.name;
  if (forceExt) name = name.replace(/\.[^./\\]+$/, '') + '.' + forceExt;
  return name;
}

async function fileToAttachment(file: File): Promise<ImageAttachment> {
  let type = file.type.toLowerCase();
  if (type === 'image/jpg') type = 'image/jpeg';
  if (DIRECT_IMAGE_TYPES.includes(type)) {
    const { base64 } = stripDataUrl(await readAsDataUrl(file));
    if (!base64) throw new Error(`"${file.name || 'image'}" is empty.`);
    const name = attachmentName(file);
    return { name: type === 'image/png' ? name : name.replace(/\.png$/i, type === 'image/jpeg' ? '.jpg' : '.webp'), mimeType: type, dataBase64: base64 };
  }
  // GIF, BMP, SVG, AVIF, … → re-encode as PNG so every vision model can read it.
  const url = URL.createObjectURL(file);
  try {
    let img: HTMLImageElement;
    try {
      img = await loadImage(url);
    } catch {
      throw new Error(`Couldn't read "${file.name || 'image'}" — ${type || 'this image type'} isn't supported.`);
    }
    const width = img.naturalWidth || img.width || 1024;
    const height = img.naturalHeight || img.height || 1024;
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Image conversion is not available in this browser.');
    ctx.drawImage(img, 0, 0, width, height);
    const { base64 } = stripDataUrl(canvas.toDataURL('image/png'));
    if (base64.length * 0.75 > MAX_IMAGE_BYTES) {
      throw new Error(`"${file.name || 'image'}" is larger than 10 MB after conversion to PNG.`);
    }
    return { name: attachmentName(file, 'png'), mimeType: 'image/png', dataBase64: base64 };
  } finally {
    URL.revokeObjectURL(url);
  }
}

const AttachmentThumb = memo(function AttachmentThumb({
  image,
  onRemove,
}: {
  image: ImageAttachment;
  onRemove: () => void;
}) {
  const src = useMemo(() => `data:${image.mimeType};base64,${image.dataBase64}`, [image]);
  return (
    <div className="lc-attachment" title={image.name}>
      <img src={src} alt={image.name} className="lc-attachment-img" draggable={false} />
      <button
        type="button"
        className="lc-attachment-remove"
        onClick={onRemove}
        title="Remove image"
        aria-label={`Remove ${image.name}`}
      >
        <X size={11} strokeWidth={2.6} aria-hidden />
      </button>
    </div>
  );
});

// ───────────────────────────── stop button (SPEC-PHASE3 §1.4) ─────────────────────────────

type StopPhase = 'stop' | 'stopping' | 'force';

/**
 * "Stop" → click (abort) → "Stopping…" → still running FORCE_STOP_AFTER_MS after the request → "Force stop".
 * `requestedAt` is the store's stopRequestedAt for the session (null when no stop was requested).
 */
function useStopPhase(requestedAt: number | null): StopPhase {
  const [forceReadyFor, setForceReadyFor] = useState<number | null>(null);
  useEffect(() => {
    if (requestedAt === null) return;
    const remaining = Math.max(0, requestedAt + FORCE_STOP_AFTER_MS - Date.now());
    const timer = window.setTimeout(() => setForceReadyFor(requestedAt), remaining);
    return () => window.clearTimeout(timer);
  }, [requestedAt]);
  if (requestedAt === null) return 'stop';
  return forceReadyFor === requestedAt ? 'force' : 'stopping';
}

const STOP_LABEL: Record<StopPhase, string> = { stop: 'Stop', stopping: 'Stopping…', force: 'Force stop' };

const StopButton = memo(function StopButton({
  phase,
  connectionLost,
  onStop,
  onForceStop,
}: {
  phase: StopPhase;
  connectionLost: boolean;
  onStop: () => void;
  onForceStop: () => void;
}) {
  const title = connectionLost
    ? 'Stop — the server connection is lost, so the run is reset here right away'
    : phase === 'stop'
      ? 'Stop (Esc)'
      : phase === 'stopping'
        ? 'Stopping… Force stop becomes available in a moment (or press Esc twice)'
        : 'Force stop — end the run immediately (Esc twice)';
  return (
    <button
      type="button"
      className="lc-send-btn lc-stop-btn"
      data-state={phase}
      aria-disabled={phase === 'stopping' || undefined}
      onClick={() => {
        if (phase === 'stop') onStop();
        else if (phase === 'force') onForceStop();
      }}
      title={title}
      aria-label={STOP_LABEL[phase]}
    >
      <Square size={10} fill="currentColor" strokeWidth={0} aria-hidden />
      <span className="lc-stop-label">{STOP_LABEL[phase]}</span>
    </button>
  );
});

type PickerName = 'model' | 'effort' | 'mode' | 'library';

// ───────────────────────────── component ─────────────────────────────

export function Composer({ session, mode, variant, hidden = false, handleRef }: ComposerProps) {
  const draftKey = draftKeyFor(session?.id ?? null, mode);
  const keyRef = useRef(draftKey);
  const [text, setTextState] = useState(() => drafts.get(draftKey)?.text ?? '');
  const [images, setImagesState] = useState<ImageAttachment[]>(() => drafts.get(draftKey)?.images ?? []);
  const imagesRef = useRef(images);
  useEffect(() => {
    imagesRef.current = images;
  }, [images]);
  const [files, setFilesState] = useState<FileAttachment[]>(() => drafts.get(draftKey)?.files ?? []);
  const filesRef = useRef(files);
  useEffect(() => {
    filesRef.current = files;
  }, [files]);

  // If the same instance is reused for another session, load that session's draft.
  useEffect(() => {
    if (keyRef.current === draftKey) return;
    keyRef.current = draftKey;
    const d = drafts.get(draftKey);
    setTextState(d?.text ?? '');
    setImagesState(d?.images ?? []);
    imagesRef.current = d?.images ?? [];
    setFilesState(d?.files ?? []);
    filesRef.current = d?.files ?? [];
  }, [draftKey]);

  const settings = useApp(selectCurrentSettings);
  const workspace = useApp(selectCurrentWorkspace);
  const model = useApp((s) => selectModel(s, settings.model));
  const models = useApp((s) => s.models);
  const running = useApp((s) => (session ? !!s.runtime[session.id]?.running : false));
  const sendMessage = useApp((s) => s.sendMessage);
  const abort = useApp((s) => s.abort);
  const forceStop = useApp((s) => s.forceStop);
  const connectionLost = useApp((s) => s.connectionLost);
  const stopRequestedAt = useApp((s) => (session ? (s.stopRequestedAt[session.id] ?? null) : null));
  const stopPhase = useStopPhase(running ? stopRequestedAt : null);
  // Image attachment policy (imagePolicy.ts): allowed with a vision model or when images get routed to one.
  const imagePolicy = useApp(useShallow(canAttachImages));
  const addToast = useApp((s) => s.addToast);
  const clearSession = useApp((s) => s.clearSession);
  const compactSession = useApp((s) => s.compactSession);
  const updateSessionSettings = useApp((s) => s.updateSessionSettings);
  const setSettingsOpen = useApp((s) => s.setSettingsOpen);
  const setWorkspacePickerOpen = useApp((s) => s.setWorkspacePickerOpen);

  const cardRef = useRef<HTMLDivElement>(null);
  const taRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const slashRef = useRef<MenuHandle>(null);
  const mentionRef = useRef<MenuHandle>(null);

  const [caret, setCaret] = useState(() => text.length);
  const [focused, setFocused] = useState(false);
  const [dismissedText, setDismissedText] = useState<string | null>(null);
  const [picker, setPicker] = useState<PickerName | null>(null);
  const [helpOpen, setHelpOpen] = useState(false);

  const setText = useCallback((next: string) => {
    setTextState(next);
    writeDraft(keyRef.current, { text: next });
  }, []);

  const updateImages = useCallback((updater: (prev: ImageAttachment[]) => ImageAttachment[]) => {
    const next = updater(imagesRef.current);
    imagesRef.current = next;
    setImagesState(next);
    writeDraft(keyRef.current, { images: next });
  }, []);

  const updateFiles = useCallback((updater: (prev: FileAttachment[]) => FileAttachment[]) => {
    const next = updater(filesRef.current);
    filesRef.current = next;
    setFilesState(next);
    writeDraft(keyRef.current, { files: next });
  }, []);

  const resetDraft = useCallback(() => {
    setTextState('');
    setImagesState([]);
    imagesRef.current = [];
    setFilesState([]);
    filesRef.current = [];
    drafts.delete(keyRef.current);
    setCaret(0);
    setDismissedText(null);
  }, []);

  /** Focus the textarea unless the user has deliberately moved focus somewhere else. */
  const focusInput = useCallback((opts: { force?: boolean; toEnd?: boolean } = {}) => {
    afterPaint(() => {
      const ta = taRef.current;
      if (!ta || ta.offsetParent === null) return;
      const active = document.activeElement;
      if (
        !opts.force &&
        active &&
        active !== document.body &&
        active !== ta &&
        !cardRef.current?.contains(active)
      ) {
        return;
      }
      ta.focus({ preventScroll: true });
      if (opts.toEnd) {
        const n = ta.value.length;
        ta.setSelectionRange(n, n);
        setCaret(n);
      }
    });
  }, []);

  useEffect(() => {
    if (!hidden) focusInput({ force: true });
  }, [hidden, focusInput]);

  // ───────── auto-grow ─────────
  const resize = useCallback(() => {
    const ta = taRef.current;
    if (!ta || ta.offsetParent === null) return;
    const max = Math.max(120, Math.round(window.innerHeight * 0.4));
    ta.style.height = 'auto';
    const h = Math.min(ta.scrollHeight, max);
    ta.style.height = `${h}px`;
    ta.style.overflowY = ta.scrollHeight > max ? 'auto' : 'hidden';
  }, []);

  useLayoutEffect(() => {
    resize();
  }, [text, hidden, variant, images.length, resize]);

  useEffect(() => {
    window.addEventListener('resize', resize);
    return () => window.removeEventListener('resize', resize);
  }, [resize]);

  // ───────── images ─────────
  const imagesAllowed = imagePolicy.allowed;
  const imageHint = imagePolicy.hint;
  const visionModelHint = useMemo(() => models.find((m) => m.capabilities.vision)?.name ?? null, [models]);
  const modelShort = settings.model ? shortModelName(settings.model) : '';

  const visionRefusal = useCallback((): string => {
    if (imageHint) return imageHint;
    const suggestion = visionModelHint ? ` like ${shortModelName(visionModelHint)}` : '';
    if (!settings.model) return `Choose a vision model${suggestion} to attach images.`;
    if (!model) return `Can't tell whether ${modelShort} can read images. Switch to an installed vision model${suggestion}.`;
    return `${modelShort} can't read images. Switch to a vision model${suggestion} to attach them.`;
  }, [imageHint, settings.model, model, modelShort, visionModelHint]);

  /** Text and code files: read as text and sent with the message (Chat and Code; no vision model needed). */
  const addTextFiles = useCallback(
    async (list: File[]) => {
      const room = MAX_TEXT_FILES - filesRef.current.length;
      if (room <= 0) {
        addToast('warning', `You can attach up to ${MAX_TEXT_FILES} files per message.`);
        return;
      }
      if (list.length > room) addToast('warning', `You can attach up to ${MAX_TEXT_FILES} files per message; the rest were skipped.`);
      const added: FileAttachment[] = [];
      for (const file of list.slice(0, room)) {
        if (file.size > MAX_TEXT_FILE_BYTES) {
          addToast('warning', `${file.name} is over 1 MB. Add its folder to the Library instead, so the model can search it.`);
          continue;
        }
        let content: string;
        try {
          content = await file.text();
        } catch {
          addToast('error', `${file.name} could not be read.`);
          continue;
        }
        if (looksBinaryText(content)) {
          addToast('warning', `${file.name} is not a text file.`);
          continue;
        }
        const truncated = content.length > MAX_TEXT_FILE_CHARS;
        added.push({ name: file.name, text: truncated ? content.slice(0, MAX_TEXT_FILE_CHARS) : content, size: file.size, ...(truncated ? { truncated: true } : {}) });
      }
      if (added.length === 0) return;
      updateFiles((prev) => [...prev, ...added]);
      focusInput();
    },
    [addToast, updateFiles, focusInput],
  );

  const addFiles = useCallback(
    async (picked: File[]) => {
      if (picked.length === 0) return;
      const imageFiles = picked.filter((f) => f.type.toLowerCase().startsWith('image/'));
      const textFiles = picked.filter((f) => !f.type.toLowerCase().startsWith('image/') && isTextFile(f));
      const skipped = picked.length - imageFiles.length - textFiles.length;
      if (skipped > 0) {
        addToast(
          'warning',
          `${skipped} file${skipped === 1 ? '' : 's'} skipped: only images and text or code files can be attached (PDF and Word are not supported yet).`,
        );
      }
      if (textFiles.length > 0) await addTextFiles(textFiles);
      if (imageFiles.length === 0) return;
      if (!imagesAllowed) {
        addToast('warning', visionRefusal());
        return;
      }
      const { accepted, errors } = checkImageAddition(imagesRef.current.length, imageFiles);
      for (const e of errors) addToast('warning', e);
      if (accepted.length === 0) return;
      const results = await Promise.allSettled(accepted.map(fileToAttachment));
      const ok: ImageAttachment[] = [];
      for (const r of results) {
        if (r.status === 'fulfilled') ok.push(r.value);
        else addToast('error', r.reason instanceof Error ? r.reason.message : String(r.reason));
      }
      if (ok.length === 0) return;
      let dropped = 0;
      updateImages((prev) => {
        const merged = [...prev, ...ok];
        dropped = Math.max(0, merged.length - MAX_IMAGES);
        return merged.slice(0, MAX_IMAGES);
      });
      if (dropped > 0) addToast('warning', `You can attach up to ${MAX_IMAGES} images per message.`);
      focusInput();
    },
    [addToast, imagesAllowed, visionRefusal, updateImages, focusInput, addTextFiles],
  );

  // [W-devtools] Browser panel "screenshot → composer": files handed over via devtoolsStore.attachToComposer.
  useEffect(
    () =>
      onComposerAttach((files) => {
        void addFiles(files);
        return true;
      }),
    [addFiles],
  );

  const onPaste = (e: ClipboardEvent<HTMLTextAreaElement>) => {
    const files = Array.from(e.clipboardData?.files ?? []);
    if (files.length === 0) return;
    // Clipboard content that also has text (e.g. spreadsheet cells) is a text paste.
    if (e.clipboardData.getData('text/plain')) return;
    e.preventDefault();
    void addFiles(files);
  };

  const onAttachClick = () => {
    fileInputRef.current?.click();
  };

  const onFileInput = (e: ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files ?? []);
    e.target.value = '';
    void addFiles(files);
  };

  // ───────── sending ─────────
  const submit = useCallback(
    async (rawText: string, imgs: ImageAttachment[], fls: FileAttachment[] = []): Promise<boolean> => {
      const body = rawText.replace(/^\s*\n/, '').trimEnd();
      if (!body.trim() && imgs.length === 0 && fls.length === 0) return false;
      if (!settings.model) {
        addToast('warning', 'Choose a model first.');
        setPicker('model');
        return false;
      }
      if (mode === 'code' && !workspace) {
        addToast('warning', 'Choose a project folder first.');
        setWorkspacePickerOpen(true);
        return false;
      }
      const key = keyRef.current;
      const previous: Draft = { text: rawText, images: imgs, files: fls };
      resetDraft();
      try {
        await sendMessage(body, imgs.length > 0 ? imgs : undefined, fls.length > 0 ? fls : undefined);
        return true;
      } catch (err) {
        // Give the user their message back if nothing new was typed meanwhile.
        if (!drafts.has(key)) {
          drafts.set(key, previous);
          if (keyRef.current === key) {
            setTextState(previous.text);
            setImagesState(previous.images);
            imagesRef.current = previous.images;
            setFilesState(previous.files ?? []);
            filesRef.current = previous.files ?? [];
          }
        }
        addToast('error', err instanceof Error ? err.message : String(err));
        return false;
      }
    },
    [settings.model, mode, workspace, addToast, setWorkspacePickerOpen, resetDraft, sendMessage],
  );

  const runSafely = useCallback(
    async (action: () => Promise<void>) => {
      try {
        await action();
      } catch (err) {
        addToast('error', err instanceof Error ? err.message : String(err));
      }
    },
    [addToast],
  );

  const runCommand = useCallback(
    async (name: SlashCommandName, args: string) => {
      resetDraft();
      switch (name) {
        case 'clear': {
          if (!session || session.messages.length === 0) return;
          if (running) {
            addToast('warning', 'Stop the current run before clearing the conversation.');
            return;
          }
          await runSafely(clearSession);
          return;
        }
        case 'compact': {
          if (!session || session.messages.length < 4) {
            addToast('info', 'Not enough conversation to compact yet.');
            return;
          }
          if (running) {
            addToast('warning', 'Wait for the current run to finish before compacting.');
            return;
          }
          await runSafely(compactSession);
          return;
        }
        case 'model': {
          if (!args) {
            setPicker('model');
            return;
          }
          const found = findModelByQuery(models, args);
          if (!found) {
            addToast('warning', `No installed model matches “${args}”.`);
            return;
          }
          await runSafely(() => updateSessionSettings({ model: found.name }));
          addToast('success', `Model: ${found.name}`);
          return;
        }
        case 'effort': {
          if (!args) {
            setPicker('effort');
            return;
          }
          const effort = parseEffortArg(args);
          if (!effort) {
            addToast('warning', `Unknown effort “${args}”. Use off, low, medium or high.`);
            return;
          }
          if (model && model.supportedEfforts.length === 0) {
            addToast('info', `${modelShort} doesn't support thinking.`);
            return;
          }
          if (model && !model.supportedEfforts.includes(effort)) {
            addToast('info', `${modelShort} doesn't support “${effortLabel(effort)}” effort.`);
            return;
          }
          await runSafely(() => updateSessionSettings({ effort }));
          addToast('success', `Thinking effort: ${effortLabel(effort)}`);
          return;
        }
        case 'mode': {
          if (!args) {
            setPicker('mode');
            return;
          }
          const permissionMode = parsePermissionModeArg(args);
          if (!permissionMode) {
            addToast('warning', `Unknown mode “${args}”. Use default, acceptEdits, plan or bypass.`);
            return;
          }
          await runSafely(() => updateSessionSettings({ permissionMode }));
          addToast('success', `Permission mode: ${PERMISSION_MODE_META[permissionMode].label}`);
          return;
        }
        case 'init':
          await submit(INIT_PROMPT, []);
          return;
        case 'settings':
          setSettingsOpen(true);
          return;
        case 'help':
          setHelpOpen(true);
          return;
      }
    },
    [
      resetDraft,
      session,
      running,
      addToast,
      runSafely,
      clearSession,
      compactSession,
      models,
      updateSessionSettings,
      model,
      modelShort,
      submit,
      setSettingsOpen,
    ],
  );

  const handleSend = () => {
    if (images.length === 0 && files.length === 0) {
      const cmd = parseSlashCommand(text, mode);
      if (cmd) {
        void runCommand(cmd.name, cmd.args);
        return;
      }
    }
    void submit(text, images, files);
  };

  // ───────── menus ─────────
  const slashQuery = getSlashQuery(text);
  const slashHasItems = slashQuery !== null && filterSlashCommands(slashQuery, mode).length > 0;
  const menusAllowed = !hidden && focused && picker === null && !helpOpen && dismissedText !== text;
  const slashOpen = menusAllowed && slashHasItems;
  const mention = menusAllowed && !slashOpen && mode === 'code' && workspace ? getMentionAtCaret(text, caret) : null;
  const mentionOpen = mention !== null;

  const dismissMenus = useCallback(() => setDismissedText(taRef.current?.value ?? ''), []);

  const onSlashSelect = useCallback(
    (cmd: SlashCommandDef) => {
      void runCommand(cmd.name, '');
    },
    [runCommand],
  );

  const onMentionSelect = (s: FileSuggestion) => {
    if (!mention) return;
    const result = applyMention(text, mention, s.path, s.isDirectory);
    setText(result.text);
    setCaret(result.caret);
    afterPaint(() => {
      const ta = taRef.current;
      if (!ta) return;
      ta.focus({ preventScroll: true });
      ta.setSelectionRange(result.caret, result.caret);
    });
  };

  const pickerChange = useMemo(() => {
    const make = (name: PickerName) => (open: boolean) => {
      setPicker((cur) => (open ? name : cur === name ? null : cur));
      if (!open) focusInput();
    };
    return { model: make('model'), effort: make('effort'), mode: make('mode'), library: make('library') };
  }, [focusInput]);

  const closeHelp = useCallback(() => {
    setHelpOpen(false);
    focusInput({ force: true });
  }, [focusInput]);

  const cycleMode = () => {
    // Read the latest settings so rapid repeated presses advance one step each.
    const current = selectCurrentSettings(useApp.getState()).permissionMode;
    void runSafely(() => updateSessionSettings({ permissionMode: nextPermissionMode(current) }));
  };

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (!focused) setFocused(true);
    if (e.nativeEvent.isComposing) return;
    if (slashOpen && slashRef.current?.handleKeyDown(e)) return;
    if (mentionOpen && mentionRef.current?.handleKeyDown(e)) return;
    if (e.key === 'Tab' && e.shiftKey && !e.ctrlKey && !e.altKey && !e.metaKey) {
      if (mode === 'code') {
        e.preventDefault();
        cycleMode();
      }
      return;
    }
    if (e.key === 'Enter' && !e.shiftKey && !e.altKey) {
      e.preventDefault();
      handleSend();
    }
  };

  useImperativeHandle(
    handleRef,
    () => ({
      focus: () => focusInput({ force: true }),
      setText: (next: string) => {
        setText(next);
        setDismissedText(null);
        afterPaint(() => {
          const ta = taRef.current;
          if (!ta || ta.offsetParent === null) return;
          ta.focus({ preventScroll: true });
          const n = ta.value.length;
          ta.setSelectionRange(n, n);
          setCaret(n);
        });
      },
      addFiles: (files: File[]) => void addFiles(files),
    }),
    [focusInput, setText, addFiles],
  );

  // ───────── render ─────────
  const hasContent = text.trim().length > 0 || images.length > 0 || files.length > 0;
  const hasMessages = !!session && session.messages.length > 0;
  const placeholder = connectionLost
    ? 'Not connected — messages are queued until the connection is back'
    : running
    ? 'Queue a follow-up — it sends when this run finishes'
    : hasMessages
      ? 'Reply to Somnus…'
      : mode === 'code'
        ? 'Describe a task…'
        : 'Message Somnus…';

  return (
    <div className="lc-composer" data-variant={variant} data-hidden={hidden || undefined} data-mode={mode}>
      <div
        ref={cardRef}
        className="lc-composer-card"
        data-focused={focused || undefined}
        onMouseDown={(e) => {
          // Clicking the card's padding focuses the input (but not when clicking controls).
          if (e.target === e.currentTarget) {
            e.preventDefault();
            taRef.current?.focus();
          }
        }}
      >
        {(images.length > 0 || files.length > 0) && (
          <div className="lc-composer-attachments">
            {files.map((f, i) => (
              <span
                key={`f${i}:${f.name}`}
                className="lc-file-chip"
                title={f.truncated ? `${f.name}: only the first part is sent, the file is very long` : f.name}
              >
                <FileText size={13} aria-hidden />
                <span className="lc-file-chip-name">{f.name}</span>
                <span className="lc-file-chip-size">
                  {formatBytes(f.size)}
                  {f.truncated ? ' · cut' : ''}
                </span>
                <button
                  type="button"
                  className="lc-file-chip-remove"
                  aria-label={`Remove ${f.name}`}
                  onClick={() => updateFiles((prev) => prev.filter((_, j) => j !== i))}
                >
                  <X size={12} aria-hidden />
                </button>
              </span>
            ))}
            {images.map((img, i) => (
              <AttachmentThumb
                key={`${i}:${img.name}:${img.dataBase64.length}`}
                image={img}
                onRemove={() => updateImages((prev) => prev.filter((_, j) => j !== i))}
              />
            ))}
            {images.length === 0 ? null : !imagesAllowed ? (
              <div className="lc-attachment-warning">
                <TriangleAlert size={13} aria-hidden />
                {imageHint ?? `${modelShort || 'This model'} can't see images — they'll be left out.`}
              </div>
            ) : (
              imageHint && (
                <div className="lc-attachment-hint" title={imageHint}>
                  <Eye size={13} aria-hidden />
                  {imageHint}
                </div>
              )
            )}
          </div>
        )}
        <textarea
          ref={taRef}
          className="lc-composer-input"
          value={text}
          rows={1}
          placeholder={placeholder}
          aria-label={placeholder}
          spellCheck
          onChange={(e) => {
            if (!focused) setFocused(true);
            setText(e.target.value);
            setCaret(e.target.selectionStart ?? e.target.value.length);
          }}
          onSelect={(e) => setCaret(e.currentTarget.selectionStart ?? 0)}
          onKeyDown={onKeyDown}
          onPaste={onPaste}
          onFocus={() => setFocused(true)}
          onBlur={() => setFocused(false)}
        />
        <div className="lc-composer-toolbar">
          <div className="lc-composer-toolbar-left">
            <button
              type="button"
              className="lc-composer-icon-btn"
              onClick={onAttachClick}
              title={
                imagesAllowed
                  ? imageHint
                    ? `Attach images or text files — ${imageHint}`
                    : 'Attach images or text files'
                  : 'Attach text or code files (images need a vision model)'
              }
              aria-label="Attach files"
            >
              <Plus size={17} aria-hidden />
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept={`image/*,${TEXT_FILE_ACCEPT}`}
              multiple
              className="lc-visually-hidden"
              tabIndex={-1}
              aria-hidden
              onChange={onFileInput}
            />
            {mode === 'code' && <PermissionModePicker open={picker === 'mode'} onOpenChange={pickerChange.mode} />}
            <LibraryPicker open={picker === 'library'} onOpenChange={pickerChange.library} />
          </div>
          <div className="lc-composer-toolbar-right">
            <ModelPicker mode={mode} open={picker === 'model'} onOpenChange={pickerChange.model} />
            <EffortPicker open={picker === 'effort'} onOpenChange={pickerChange.effort} />
            {session && <ContextMeter session={session} />}
            {running ? (
              <>
                {hasContent && (
                  <button
                    type="button"
                    className="lc-composer-icon-btn lc-queue-btn"
                    onClick={handleSend}
                    title="Queue message (Enter) — sends when the current run finishes"
                    aria-label="Queue message"
                  >
                    <CornerDownLeft size={16} aria-hidden />
                  </button>
                )}
                <StopButton
                  phase={connectionLost ? 'stop' : stopPhase}
                  connectionLost={connectionLost}
                  onStop={abort}
                  onForceStop={forceStop}
                />
              </>
            ) : (
              <button
                type="button"
                className="lc-send-btn"
                onClick={handleSend}
                disabled={!hasContent}
                title="Send (Enter)"
                aria-label="Send message"
              >
                <ArrowUp size={17} strokeWidth={2.4} aria-hidden />
              </button>
            )}
          </div>
        </div>
      </div>

      <SlashMenu
        open={slashOpen}
        anchorRef={cardRef}
        query={slashQuery ?? ''}
        mode={mode}
        onSelect={onSlashSelect}
        onClose={dismissMenus}
        handleRef={slashRef}
      />
      {mode === 'code' && workspace && (
        <MentionMenu
          open={mentionOpen}
          anchorRef={cardRef}
          workspace={workspace}
          query={mention?.query ?? ''}
          onSelect={onMentionSelect}
          onClose={dismissMenus}
          handleRef={mentionRef}
        />
      )}
      <HelpDialog open={helpOpen} onClose={closeHelp} mode={mode} />
    </div>
  );
}
