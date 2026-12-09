import { useCallback, useEffect, useMemo, useRef, useState, type ComponentType, type ReactNode } from 'react';
import { clsx } from 'clsx';
import {
  AppWindow,
  Bot,
  Brain,
  Check,
  Cloud,
  Copy,
  Cpu,
  Eye,
  FolderOpen,
  GraduationCap,
  Info,
  KeyRound,
  LoaderCircle,
  Monitor,
  Moon,
  Plug,
  RefreshCw,
  ScrollText,
  Settings2,
  Sun,
  Wrench,
} from 'lucide-react';
import type { McpWorkspaceState } from '../../shared/mcp';
import type { Effort, GlobalSettings, ModelInfo, OllamaStatus, PermissionMode } from '../../shared/protocol';
import { devtoolsApi, type AboutInfo } from '../api/devtoolsApi';
import { api } from '../api/rest';
import { errorMessage, formatBytes, formatTokens } from '../lib/format';
import { CONTEXT_WINDOW_OPTIONS, selectCurrentWorkspace, useApp } from '../state/store';
import { LogoMark, PRODUCT_NAME } from './brand';
import { Modal } from './common/Modal';
import { pickVisionModelName } from './conversation/imagePolicy';
import { copyText } from './messages/CopyButton';
import {
  BROWSER_VIEWPORT_LIMITS,
  VIEWPORT_PRESETS,
  clampViewport,
  validateExecutablePath,
  validateHuggingFaceToken,
  visionModelChoices,
} from './settingsLogic';
import { CloudModelsSection } from './settings/CloudModelsSection';

type SectionId = 'general' | 'models' | 'cloud' | 'agent' | 'vision' | 'browser' | 'tools' | 'training' | 'instructions' | 'about';
type SaveFn = (patch: Partial<GlobalSettings>) => Promise<void>;

const SECTIONS: { id: SectionId; label: string; icon: ComponentType<{ size?: number }> }[] = [
  { id: 'general', label: 'General', icon: Settings2 },
  { id: 'models', label: 'Models', icon: Cpu },
  { id: 'cloud', label: 'Cloud models', icon: Cloud },
  { id: 'agent', label: 'Code agent', icon: Bot },
  { id: 'vision', label: 'Vision', icon: Eye },
  { id: 'browser', label: 'Browser', icon: AppWindow },
  { id: 'tools', label: 'Tools', icon: Wrench },
  { id: 'training', label: 'Training', icon: GraduationCap },
  { id: 'instructions', label: 'Instructions', icon: ScrollText },
  { id: 'about', label: 'About', icon: Info },
];

const EFFORT_OPTIONS: { value: Effort; label: string; title: string }[] = [
  { value: 'off', label: 'Off', title: 'Fastest' },
  { value: 'low', label: 'Low', title: 'Quick reasoning' },
  { value: 'medium', label: 'Medium', title: 'Balanced' },
  { value: 'high', label: 'High', title: 'Deepest reasoning — slower' },
];

const PERMISSION_MODES: { value: PermissionMode; label: string; description: string }[] = [
  {
    value: 'default',
    label: 'Ask before edits',
    description: 'Read-only tools run freely; file edits, commands and external requests ask first.',
  },
  {
    value: 'acceptEdits',
    label: 'Accept edits',
    description: 'File edits inside the project are applied automatically; commands still ask.',
  },
  { value: 'plan', label: 'Plan mode', description: 'The agent only reads and investigates, then proposes a plan.' },
  {
    value: 'bypass',
    label: 'Bypass permissions',
    description: 'Everything runs without asking. Only use this in projects you trust.',
  },
];

const SHELL_OPTIONS: { value: GlobalSettings['shell']; label: string }[] = [
  { value: 'powershell', label: 'PowerShell' },
  { value: 'cmd', label: 'Command Prompt (cmd)' },
  { value: 'bash', label: 'Git Bash' },
];

const DEFAULT_OLLAMA_URL = 'http://127.0.0.1:11434';
const HF_TOKENS_URL = 'https://huggingface.co/settings/tokens';

const SHORTCUTS: { label: string; keys: string[] }[] = [
  { label: 'New chat / session', keys: ['Ctrl', 'N'] },
  { label: 'Toggle sidebar', keys: ['Ctrl', 'B'] },
  { label: 'Open settings', keys: ['Ctrl', ','] },
  { label: 'Stop the current run', keys: ['Esc'] },
  { label: 'Force stop', keys: ['Esc', 'Esc'] },
  { label: 'Send message', keys: ['Enter'] },
  { label: 'New line', keys: ['Shift', 'Enter'] },
  { label: 'Cycle permission mode', keys: ['Shift', 'Tab'] },
];

function openExternal(url: string): void {
  const desktop = typeof window !== 'undefined' ? window.localClaudeDesktop : undefined;
  if (desktop) void desktop.openExternal(url);
  else window.open(url, '_blank', 'noopener,noreferrer');
}

export default function SettingsDialog() {
  const open = useApp((s) => s.ui.settingsOpen);
  const close = useCallback(() => useApp.getState().setSettingsOpen(false), []);
  return (
    <Modal
      open={open}
      onClose={close}
      title="Settings"
      width={880}
      footer={
        <button type="button" className="lc-btn lc-btn-primary" onClick={close}>
          Done
        </button>
      }
    >
      {open && <SettingsBody />}
    </Modal>
  );
}

function SettingsBody() {
  const settings = useApp((s) => s.settings);
  const [section, setSection] = useState<SectionId>('general');
  const [saving, setSaving] = useState(0);

  const save = useCallback<SaveFn>(async (patch) => {
    setSaving((n) => n + 1);
    try {
      await useApp.getState().updateSettings(patch);
    } finally {
      setSaving((n) => Math.max(0, n - 1));
    }
  }, []);

  if (!settings) {
    return (
      <div className="lc-settings-unavailable">
        Settings can't be loaded because the {PRODUCT_NAME} server isn't reachable.
        <div>
          <button type="button" className="lc-btn" onClick={() => window.location.reload()}>
            Reload
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="lc-settings">
      <nav className="lc-settings-nav" aria-label="Settings sections">
        {SECTIONS.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            type="button"
            className={clsx('lc-settings-nav-item', section === id && 'is-active')}
            onClick={() => setSection(id)}
            aria-current={section === id ? 'page' : undefined}
          >
            <Icon size={16} />
            <span>{label}</span>
          </button>
        ))}
        <div className="lc-settings-savestate" role="status">
          {saving > 0 ? (
            <>
              <LoaderCircle size={12} className="lc-spin" /> Saving…
            </>
          ) : (
            <>
              <Check size={12} /> Changes save automatically
            </>
          )}
        </div>
      </nav>
      <div className="lc-settings-content" key={section}>
        {section === 'general' && <GeneralSection settings={settings} save={save} />}
        {section === 'models' && <ModelsSection settings={settings} save={save} />}
        {section === 'cloud' && <CloudModelsSection />}
        {section === 'agent' && <AgentSection settings={settings} save={save} />}
        {section === 'vision' && <VisionSection settings={settings} save={save} />}
        {section === 'browser' && <BrowserSection settings={settings} save={save} />}
        {section === 'tools' && <ToolsSection settings={settings} save={save} />}
        {section === 'training' && <TrainingSection settings={settings} save={save} />}
        {section === 'instructions' && <InstructionsSection settings={settings} save={save} />}
        {section === 'about' && <AboutSection />}
      </div>
    </div>
  );
}

interface SectionProps {
  settings: GlobalSettings;
  save: SaveFn;
}

// ───────────────────────────── sections ─────────────────────────────

function validateOllamaUrl(value: string): string | null {
  try {
    const url = new URL(value);
    if (url.protocol !== 'http:' && url.protocol !== 'https:') return 'Use an http:// or https:// URL.';
    return null;
  } catch {
    return `Enter a valid URL, e.g. ${DEFAULT_OLLAMA_URL}`;
  }
}

function GeneralSection({ settings, save }: SectionProps) {
  const [urlError, setUrlError] = useState<string | null>(null);
  const [testing, setTesting] = useState(false);
  const [result, setResult] = useState<OllamaStatus | null>(null);

  const applyUrl = (draft: string): boolean => {
    const value = draft.trim().replace(/\/+$/, '');
    const err = validateOllamaUrl(value);
    setUrlError(err);
    if (err) return false;
    if (value !== settings.ollamaUrl) void save({ ollamaUrl: value }).then(() => setResult(null));
    return true;
  };
  const url = useCommittedDraft(settings.ollamaUrl, applyUrl);

  const test = async () => {
    if (testing) return;
    const value = url.draft.trim().replace(/\/+$/, '');
    const err = validateOllamaUrl(value);
    setUrlError(err);
    if (err) return;
    setTesting(true);
    setResult(null);
    try {
      url.markClean();
      if (value !== settings.ollamaUrl) await save({ ollamaUrl: value });
      const status = await api.status();
      setResult(status);
      if (status.ok) void useApp.getState().refreshModels();
    } catch (e) {
      setResult({ ok: false, url: value, version: null, error: errorMessage(e) });
    } finally {
      setTesting(false);
    }
  };

  return (
    <>
      <SettingsSection title="Ollama">
        <SettingRow
          label="Server URL"
          description={`Where your Ollama server is running. ${PRODUCT_NAME} talks to it for models and chat.`}
          stacked
        >
          <div className="lc-inline-field">
            <input
              className={clsx('lc-input lc-mono', urlError && 'is-invalid')}
              value={url.draft}
              onChange={(e) => url.setDraft(e.target.value)}
              onBlur={url.commit}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault();
                  url.commit();
                }
              }}
              placeholder={DEFAULT_OLLAMA_URL}
              spellCheck={false}
              aria-label="Ollama server URL"
              aria-invalid={!!urlError}
            />
            <button type="button" className="lc-btn" onClick={() => void test()} disabled={testing}>
              {testing ? <LoaderCircle size={14} className="lc-spin" /> : <Plug size={14} />}
              Test connection
            </button>
            {settings.ollamaUrl !== DEFAULT_OLLAMA_URL && (
              <button
                type="button"
                className="lc-btn lc-btn-ghost"
                onClick={() => {
                  url.replace(DEFAULT_OLLAMA_URL);
                  setUrlError(null);
                  setResult(null);
                  void save({ ollamaUrl: DEFAULT_OLLAMA_URL });
                }}
                title={`Reset to ${DEFAULT_OLLAMA_URL}`}
              >
                Reset
              </button>
            )}
          </div>
          {urlError && <div className="lc-field-error">{urlError}</div>}
          {result && (
            <div className={clsx('lc-test-result', result.ok ? 'is-ok' : 'is-bad')} role="status">
              <span className="lc-test-dot" aria-hidden="true" />
              {result.ok
                ? `Connected — Ollama ${result.version ?? ''}`.trim()
                : (result.error ?? `Can't reach Ollama at ${result.url}`)}
            </div>
          )}
        </SettingRow>
      </SettingsSection>

      <SettingsSection title="Appearance">
        <SettingRow label="Theme" description="System follows your operating system's light or dark setting.">
          <Segmented
            ariaLabel="Theme"
            value={settings.theme}
            onChange={(theme) => void save({ theme })}
            options={[
              { value: 'system', label: 'System', icon: <Monitor size={14} /> },
              { value: 'light', label: 'Light', icon: <Sun size={14} /> },
              { value: 'dark', label: 'Dark', icon: <Moon size={14} /> },
            ]}
          />
        </SettingRow>
      </SettingsSection>

      <SettingsSection title="Keyboard shortcuts">
        <div className="lc-shortcuts">
          {SHORTCUTS.map((s) => (
            <Fragmentish key={s.label}>
              <span>{s.label}</span>
              <span className="lc-shortcut-keys">
                {s.keys.map((k, i) => (
                  <kbd key={`${k}-${i}`} className="lc-kbd">
                    {k}
                  </kbd>
                ))}
              </span>
            </Fragmentish>
          ))}
        </div>
      </SettingsSection>
    </>
  );
}

/** Keyed fragment wrapper that renders its children directly (keeps the CSS grid flat). */
function Fragmentish({ children }: { children: ReactNode }) {
  return <>{children}</>;
}

function validateKeepAlive(value: string): string | null {
  if (/^-?(?:\d+(?:\.\d+)?(?:ns|us|µs|ms|s|m|h)?)+$/.test(value)) return null;
  return 'Use a duration like "30m", "2h", "0" (unload immediately) or "-1" (keep loaded).';
}

function ModelsSection({ settings, save }: SectionProps) {
  const models = useApp((s) => s.models);
  const ollama = useApp((s) => s.ollama);
  const [refreshing, setRefreshing] = useState(false);

  const refresh = async () => {
    if (refreshing) return;
    setRefreshing(true);
    try {
      await useApp.getState().refreshModels();
    } finally {
      setRefreshing(false);
    }
  };

  const contextOptions = CONTEXT_WINDOW_OPTIONS.includes(settings.defaultContextWindow)
    ? CONTEXT_WINDOW_OPTIONS
    : [...CONTEXT_WINDOW_OPTIONS, settings.defaultContextWindow].sort((a, b) => a - b);

  return (
    <>
      <SettingsSection title="Defaults for new conversations">
        <SettingRow label="Chat model" description="Used when you start a new chat. Automatic picks a capable local model.">
          <ModelSelect
            mode="chat"
            value={settings.defaultChatModel}
            models={models}
            onChange={(v) => void save({ defaultChatModel: v })}
          />
        </SettingRow>
        <SettingRow
          label="Code model"
          description="Used for new coding sessions. Models with native tool support work best."
        >
          <ModelSelect
            mode="code"
            value={settings.defaultCodeModel}
            models={models}
            onChange={(v) => void save({ defaultCodeModel: v })}
          />
        </SettingRow>
        <SettingRow
          label="Effort"
          description="How much thinking models reason before answering. Higher is slower but more careful."
        >
          <Segmented
            ariaLabel="Default effort"
            value={settings.defaultEffort}
            onChange={(defaultEffort) => void save({ defaultEffort })}
            options={EFFORT_OPTIONS.map((o) => ({ value: o.value, label: o.label, title: o.title }))}
          />
        </SettingRow>
        <SettingRow
          label="Context window"
          description="How many tokens of conversation the model keeps in view. Larger windows use more memory."
        >
          <select
            className="lc-input lc-select"
            value={settings.defaultContextWindow}
            onChange={(e) => void save({ defaultContextWindow: Number(e.target.value) })}
            aria-label="Default context window"
          >
            {contextOptions.map((n) => (
              <option key={n} value={n}>
                {formatTokens(n)} tokens
              </option>
            ))}
          </select>
        </SettingRow>
        <SettingRow
          label="Keep alive"
          description='How long Ollama keeps a model loaded after a request, e.g. "30m". Use "-1" to keep it loaded.'
        >
          <TextSetting
            value={settings.keepAlive}
            validate={validateKeepAlive}
            onCommit={(keepAlive) => void save({ keepAlive })}
            ariaLabel="Keep alive"
            mono
          />
        </SettingRow>
      </SettingsSection>

      <SettingsSection
        title={`Installed models${models.length > 0 ? ` (${models.length})` : ''}`}
        action={
          <button type="button" className="lc-btn lc-btn-sm" onClick={() => void refresh()} disabled={refreshing}>
            <RefreshCw size={13} className={refreshing ? 'lc-spin' : undefined} />
            Refresh
          </button>
        }
      >
        {models.length === 0 ? (
          <div className="lc-settings-note">
            {ollama && !ollama.ok ? (
              <>
                Ollama isn't reachable{ollama.url ? ` at ${ollama.url}` : ''}. Start Ollama, then refresh.
              </>
            ) : (
              <>
                No models found. Pull one with <code>ollama pull qwen3.6</code>, then refresh.
              </>
            )}
          </div>
        ) : (
          <ModelsTable models={models} />
        )}
      </SettingsSection>
    </>
  );
}

function modelOptionLabel(m: ModelInfo): string {
  const parts = [m.name];
  if (m.parameterSize) parts.push(m.parameterSize);
  if (m.isCloud) parts.push('cloud');
  return parts.join(' · ');
}

function ModelSelect({
  mode,
  value,
  models,
  onChange,
}: {
  mode: 'chat' | 'code';
  value: string | null;
  models: ModelInfo[];
  onChange: (value: string | null) => void;
}) {
  const installed = !value || models.some((m) => m.name === value);
  const withTools = models.filter((m) => m.capabilities.tools);
  const withoutTools = models.filter((m) => !m.capabilities.tools);
  return (
    <select
      className="lc-input lc-select"
      value={value ?? ''}
      onChange={(e) => onChange(e.target.value || null)}
      aria-label={mode === 'chat' ? 'Default chat model' : 'Default code model'}
    >
      <option value="">Automatic</option>
      {!installed && value && <option value={value}>{value} (not installed)</option>}
      {mode === 'code' ? (
        <>
          {withTools.length > 0 && (
            <optgroup label="Native tool support">
              {withTools.map((m) => (
                <option key={m.name} value={m.name}>
                  {modelOptionLabel(m)}
                </option>
              ))}
            </optgroup>
          )}
          {withoutTools.length > 0 && (
            <optgroup label="No native tool support (less reliable)">
              {withoutTools.map((m) => (
                <option key={m.name} value={m.name}>
                  {modelOptionLabel(m)}
                </option>
              ))}
            </optgroup>
          )}
        </>
      ) : (
        models.map((m) => (
          <option key={m.name} value={m.name}>
            {modelOptionLabel(m)}
          </option>
        ))
      )}
    </select>
  );
}

function ModelsTable({ models }: { models: ModelInfo[] }) {
  return (
    <div className="lc-table-wrap">
      <table className="lc-models-table">
        <thead>
          <tr>
            <th scope="col">Name</th>
            <th scope="col">Parameters</th>
            <th scope="col">Size</th>
            <th scope="col">Context</th>
            <th scope="col">Capabilities</th>
          </tr>
        </thead>
        <tbody>
          {models.map((m) => (
            <tr key={m.name}>
              <td>
                <span className="lc-mono">{m.name}</span>
                {m.quantization && <span className="lc-models-quant">{m.quantization}</span>}
              </td>
              <td>{m.parameterSize || '—'}</td>
              <td>{m.isCloud ? 'Remote' : formatBytes(m.sizeBytes)}</td>
              <td>{m.contextLength ? formatTokens(m.contextLength) : '—'}</td>
              <td>
                <CapabilityBadges model={m} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function CapabilityBadges({ model }: { model: ModelInfo }) {
  const caps = model.capabilities;
  const badges: { key: string; label: string; icon: ReactNode }[] = [];
  if (caps.tools) badges.push({ key: 'tools', label: 'Tools', icon: <Wrench size={11} /> });
  if (caps.thinking) badges.push({ key: 'thinking', label: 'Thinking', icon: <Brain size={11} /> });
  if (caps.vision) badges.push({ key: 'vision', label: 'Vision', icon: <Eye size={11} /> });
  if (model.isCloud) badges.push({ key: 'cloud', label: 'Cloud', icon: <Cloud size={11} /> });
  if (badges.length === 0) badges.push({ key: 'text', label: 'Text only', icon: null });
  return (
    <div className="lc-cap-badges">
      {badges.map((b) => (
        <span key={b.key} className="lc-badge lc-cap-badge" data-cap={b.key}>
          {b.icon}
          {b.label}
        </span>
      ))}
    </div>
  );
}

function AgentSection({ settings, save }: SectionProps) {
  const permission = PERMISSION_MODES.find((p) => p.value === settings.defaultPermissionMode) ?? PERMISSION_MODES[0];
  return (
    <>
      <SettingsSection title="Code agent">
        <SettingRow label="Permission mode" description={permission.description}>
          <select
            className="lc-input lc-select"
            value={settings.defaultPermissionMode}
            onChange={(e) => void save({ defaultPermissionMode: e.target.value as PermissionMode })}
            aria-label="Default permission mode"
          >
            {PERMISSION_MODES.map((p) => (
              <option key={p.value} value={p.value}>
                {p.label}
              </option>
            ))}
          </select>
        </SettingRow>
        <SettingRow
          label="Max agent steps"
          description="Model calls allowed for one message before the agent pauses and waits for you."
        >
          <NumberSetting
            value={settings.maxAgentTurns}
            min={1}
            max={1000}
            suffix="steps"
            ariaLabel="Max agent steps"
            onCommit={(maxAgentTurns) => void save({ maxAgentTurns })}
          />
        </SettingRow>
        <SettingRow
          label="Command timeout"
          description="Commands are stopped after this long. Dev servers and watchers run as background processes instead."
        >
          <NumberSetting
            value={Math.round(settings.commandTimeoutMs / 1000)}
            min={5}
            max={600}
            suffix="seconds"
            ariaLabel="Command timeout in seconds"
            onCommit={(seconds) => void save({ commandTimeoutMs: seconds * 1000 })}
          />
        </SettingRow>
        <SettingRow label="Shell" description="Used to run commands, background processes and terminals.">
          <select
            className="lc-input lc-select"
            value={settings.shell}
            onChange={(e) => void save({ shell: e.target.value as GlobalSettings['shell'] })}
            aria-label="Shell"
          >
            {SHELL_OPTIONS.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
        </SettingRow>
      </SettingsSection>

      <SettingsSection title="Context management">
        <SettingRow
          label="Auto-compact"
          description="Summarize older messages automatically when the conversation approaches the context window."
        >
          <Switch
            checked={settings.autoCompact}
            label="Auto-compact"
            onChange={(autoCompact) => void save({ autoCompact })}
          />
        </SettingRow>
        <SettingRow label="Compact at" description="How full the context window gets before compaction kicks in.">
          <ThresholdSlider
            value={settings.compactThreshold}
            disabled={!settings.autoCompact}
            onCommit={(compactThreshold) => void save({ compactThreshold })}
          />
        </SettingRow>
      </SettingsSection>
    </>
  );
}

function VisionSection({ settings, save }: SectionProps) {
  const models = useApp((s) => s.models);
  const choices = useMemo(() => visionModelChoices(models, settings.visionModel), [models, settings.visionModel]);
  const resolved = pickVisionModelName(models, settings);
  const hasVision = models.some((m) => m.capabilities.vision);

  let modelDescription: string;
  if (!resolved) modelDescription = 'Install a vision-capable model so images can be read.';
  else if (settings.visionModel && resolved !== settings.visionModel) {
    modelDescription = `${settings.visionModel} isn't available — images are currently read by ${resolved}.`;
  } else modelDescription = `Images are read by ${resolved}. Automatic prefers qwen3-vl, else the first vision model.`;

  return (
    <SettingsSection title="Vision">
      <SettingRow label="Vision model" description={modelDescription}>
        <select
          className="lc-input lc-select"
          value={settings.visionModel ?? ''}
          onChange={(e) => void save({ visionModel: e.target.value || null })}
          aria-label="Vision model"
        >
          <option value="">{!settings.visionModel && resolved ? `Automatic · ${resolved}` : 'Automatic'}</option>
          {choices.map((c) => (
            <option key={c.value} value={c.value}>
              {c.label}
            </option>
          ))}
        </select>
      </SettingRow>
      <SettingRow
        label="Describe images automatically"
        description="When the conversation's model can't see images, the vision model describes attachments and screenshots, and the model reads that description."
      >
        <Switch
          checked={settings.autoVisionRouting}
          label="Describe images automatically"
          onChange={(autoVisionRouting) => void save({ autoVisionRouting })}
        />
      </SettingRow>
      {!hasVision && (
        <div className="lc-settings-note">
          No vision model is installed. Pull one with <code>ollama pull qwen3-vl</code>, then refresh the models.
        </div>
      )}
    </SettingsSection>
  );
}

function BrowserSection({ settings, save }: SectionProps) {
  const vp = settings.browserViewport ?? { width: 1280, height: 800 };
  const L = BROWSER_VIEWPORT_LIMITS;
  const saveViewport = (width: number, height: number) => {
    const next = { width: clampViewport('width', width), height: clampViewport('height', height) };
    if (next.width !== vp.width || next.height !== vp.height) void save({ browserViewport: next });
  };

  return (
    <>
      <SettingsSection title="Agent browser">
        <SettingRow label="Browser" description="Automatic uses Microsoft Edge, then Google Chrome. Nothing is downloaded.">
          <Segmented
            ariaLabel="Browser"
            value={settings.browserChannel}
            onChange={(browserChannel) => void save({ browserChannel })}
            options={[
              { value: 'auto', label: 'Automatic' },
              { value: 'msedge', label: 'Edge' },
              { value: 'chrome', label: 'Chrome' },
            ]}
          />
        </SettingRow>
        <SettingRow
          label="Browser executable"
          description="Optional: the full path to a Chromium-based browser. When set, it is used instead of the choice above."
          stacked
        >
          <TextSetting
            value={settings.browserExecutablePath}
            validate={validateExecutablePath}
            onCommit={(browserExecutablePath) => void save({ browserExecutablePath })}
            ariaLabel="Browser executable path"
            placeholder="C:\Program Files\Google\Chrome\Application\chrome.exe"
            mono
            allowEmpty
          />
        </SettingRow>
        <SettingRow
          label="Headless"
          description={
            settings.browserHeadless
              ? 'The browser runs without a window — watch and use it in the Browser panel.'
              : 'A browser window also opens on your desktop while the agent uses it.'
          }
        >
          <Switch
            checked={settings.browserHeadless}
            label="Headless browser"
            onChange={(browserHeadless) => void save({ browserHeadless })}
          />
        </SettingRow>
        <SettingRow
          label="Viewport"
          description={`Page size in CSS pixels — width ${L.minWidth}–${L.maxWidth}, height ${L.minHeight}–${L.maxHeight}.`}
          stacked
        >
          <div className="lc-viewport-fields">
            <NumberSetting
              value={vp.width}
              min={L.minWidth}
              max={L.maxWidth}
              suffix="px"
              ariaLabel="Viewport width"
              onCommit={(width) => saveViewport(width, vp.height)}
            />
            <span className="lc-viewport-x" aria-hidden="true">
              ×
            </span>
            <NumberSetting
              value={vp.height}
              min={L.minHeight}
              max={L.maxHeight}
              suffix="px"
              ariaLabel="Viewport height"
              onCommit={(height) => saveViewport(vp.width, height)}
            />
          </div>
          <div className="lc-viewport-presets" role="group" aria-label="Viewport presets">
            {VIEWPORT_PRESETS.map((p) => {
              const active = p.width === vp.width && p.height === vp.height;
              return (
                <button
                  key={p.label}
                  type="button"
                  className="lc-btn lc-btn-sm lc-btn-mono"
                  data-active={active || undefined}
                  aria-pressed={active}
                  onClick={() => saveViewport(p.width, p.height)}
                >
                  {p.label} {p.width}×{p.height}
                </button>
              );
            })}
          </div>
        </SettingRow>
      </SettingsSection>
      <div className="lc-settings-note">
        Browser changes apply the next time the agent's browser starts. To apply them now, close the browser from the
        Browser panel.
      </div>
    </>
  );
}

function ToolsSection({ settings, save }: SectionProps) {
  return (
    <>
      <SettingsSection title="Agent tools">
        <SettingRow
          label="Terminal"
          description="Interactive terminals for prompts, REPLs and command-line tools that ask questions."
        >
          <Switch
            checked={settings.enableTerminalTools}
            label="Terminal tool"
            onChange={(enableTerminalTools) => void save({ enableTerminalTools })}
          />
        </SettingRow>
        <SettingRow
          label="Browser"
          description="Open local apps and web pages, click and type, read the console and take screenshots."
        >
          <Switch
            checked={settings.enableBrowserTools}
            label="Browser tool"
            onChange={(enableBrowserTools) => void save({ enableBrowserTools })}
          />
        </SettingRow>
        <SettingRow
          label="Vision"
          description="Look at image files and take screenshots of the browser or the screen. Screen captures always ask first."
        >
          <Switch
            checked={settings.enableVisionTools}
            label="Vision tools"
            onChange={(enableVisionTools) => void save({ enableVisionTools })}
          />
        </SettingRow>
      </SettingsSection>
      <SettingsSection title="MCP servers">
        <SettingRow
          label="Project MCP tools"
          description={
            <>
              Servers declared in the project&apos;s <code>.mcp.json</code> are started with the project and their tools are offered as{' '}
              <code>server__tool</code>. Read-only tools run without asking; other tools ask once per tool.
            </>
          }
        >
          <Switch checked={settings.enableMcpTools} label="MCP tools" onChange={(enableMcpTools) => void save({ enableMcpTools })} />
        </SettingRow>
        <McpServersPanel enabled={settings.enableMcpTools} />
      </SettingsSection>
      <SettingsSection title="Panels">
        <SettingRow
          label="Follow the agent"
          description="Open the Terminal or Browser panel automatically the first time the agent uses it in a run."
        >
          <Switch
            checked={settings.followAgentPanels}
            label="Follow the agent"
            onChange={(followAgentPanels) => void save({ followAgentPanels })}
          />
        </SettingRow>
      </SettingsSection>
      <div className="lc-settings-note">Tool changes apply from the next message you send.</div>
    </>
  );
}

/** The MCP servers of the current workspace (SPEC-PHASE3 §16): status, tools, log, reload / restart. */
function McpServersPanel({ enabled }: { enabled: boolean }) {
  const workspace = useApp(selectCurrentWorkspace);
  const [state, setState] = useState<McpWorkspaceState | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async (fn: () => Promise<McpWorkspaceState>) => {
    setBusy(true);
    setError(null);
    try {
      setState(await fn());
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }, []);

  useEffect(() => {
    if (!workspace) {
      setState(null);
      return;
    }
    void load(() => api.mcpStatus(workspace));
  }, [workspace, enabled, load]);

  if (!workspace) return <div className="lc-settings-note">Open a project to see its MCP servers.</div>;

  const servers = state?.servers ?? [];
  return (
    <div className="lc-mcp-panel">
      <div className="lc-mcp-head">
        <span className="lc-mcp-title">
          {!state ? 'Loading…' : !state.configFound ? 'No .mcp.json in this project' : `${servers.length} server${servers.length === 1 ? '' : 's'} · ${state.toolCount} tool${state.toolCount === 1 ? '' : 's'} offered`}
        </span>
        <button type="button" className="lc-btn lc-btn-sm" disabled={busy} onClick={() => void load(() => api.mcpReload(workspace))}>
          <RefreshCw size={12} /> Reload
        </button>
      </div>
      {error && <div className="lc-mcp-error">{error}</div>}
      {state && state.configFound && !state.approved && servers.length > 0 && (
        <div className="lc-mcp-approve" role="alert">
          <div>
            <strong>This project wants to run {servers.length === 1 ? 'a program' : `${servers.length} programs`} on your PC.</strong> They
            are listed below with their exact commands. Only allow them if you trust where this project came from: an MCP
            server can do anything a program can.
          </div>
          <button
            type="button"
            className="lc-btn lc-btn-sm lc-btn-primary"
            disabled={busy || !enabled}
            onClick={() => void load(() => api.mcpApprove(workspace))}
          >
            Allow and start
          </button>
        </div>
      )}
      {state?.configErrors.map((e, i) => (
        <div key={i} className="lc-mcp-error">
          {e}
        </div>
      ))}
      {servers.map((s) => (
        <div key={s.id} className="lc-mcp-server">
          <div className="lc-mcp-server-head">
            <Plug size={13} aria-hidden />
            <span className="lc-mcp-server-name">{s.id}</span>
            <span className={clsx('lc-badge', `is-${s.status}`)}>{s.status}</span>
            {s.serverName && (
              <span className="lc-mcp-meta">
                {s.serverName} {s.serverVersion}
              </span>
            )}
            <span className="lc-mcp-spacer" />
            <button type="button" className="lc-btn lc-btn-sm lc-btn-ghost" disabled={busy || !enabled} onClick={() => void load(() => api.mcpRestart(workspace, s.id))}>
              Restart
            </button>
          </div>
          <code className="lc-mcp-command">{[s.command, ...s.args].join(' ')}</code>
          {s.error && <div className="lc-mcp-error">{s.error}</div>}
          {s.tools.length > 0 && (
            <div className="lc-mcp-tools">
              {s.tools.map((t) => (
                <span key={t.name} className={clsx('lc-mcp-tool', t.readOnly && 'is-readonly')} title={t.description || t.name}>
                  {t.name}
                </span>
              ))}
            </div>
          )}
          {s.instructions && <div className="lc-mcp-meta">{s.instructions}</div>}
          {s.status === 'failed' && s.log && <pre className="lc-mcp-log">{s.log}</pre>}
        </div>
      ))}
      {!enabled && state?.configFound && <div className="lc-settings-note">MCP tools are off: the servers are listed but not started.</div>}
      {enabled && state?.configFound && servers.length > 0 && (
        <div className="lc-settings-note">
          Green = ready. Read-only tools are marked; every other tool asks for permission the first time it is used in a session.
        </div>
      )}
    </div>
  );
}

function TrainingSection({ settings, save }: SectionProps) {
  return (
    <SettingsSection title="Training">
      <SettingRow
        label="Device"
        description="Automatic trains on the GPU when PyTorch can use it (AMD ROCm or NVIDIA CUDA), otherwise on the CPU, which is much slower."
      >
        <Segmented
          ariaLabel="Training device"
          value={settings.trainingDevice}
          onChange={(trainingDevice) => void save({ trainingDevice })}
          options={[
            { value: 'auto', label: 'Automatic' },
            { value: 'gpu', label: 'GPU' },
            { value: 'cpu', label: 'CPU' },
          ]}
        />
      </SettingRow>
      <SettingRow
        label="Hugging Face token"
        description={
          <>
            Needed for gated models (Llama, Gemma) and higher download limits. It is stored on this computer and never
            shown again.{' '}
            <button type="button" className="lc-settings-link" onClick={() => openExternal(HF_TOKENS_URL)}>
              Create a read token
            </button>
          </>
        }
        stacked
      >
        <HuggingFaceTokenField tokenSet={settings.huggingfaceTokenSet} />
      </SettingRow>
    </SettingsSection>
  );
}

/**
 * Write-only token field. The token goes straight to `PUT /api/settings` and never enters the app store (the server
 * replies with `huggingfaceToken: ''` + `huggingfaceTokenSet`).
 */
function HuggingFaceTokenField({ tokenSet }: { tokenSet: boolean }) {
  const [draft, setDraft] = useState('');
  const [editing, setEditing] = useState(!tokenSet);
  const [busy, setBusy] = useState<'save' | 'remove' | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const warning = draft.trim() ? validateHuggingFaceToken(draft).warning : null;

  useEffect(() => {
    if (!tokenSet) setEditing(true);
  }, [tokenSet]);

  const put = async (patch: Partial<GlobalSettings>, kind: 'save' | 'remove'): Promise<GlobalSettings | null> => {
    setBusy(kind);
    setError(null);
    setNotice(null);
    try {
      const saved = await api.putSettings(patch);
      useApp.setState({ settings: saved });
      return saved;
    } catch (e) {
      setError(errorMessage(e));
      return null;
    } finally {
      setBusy(null);
    }
  };

  const saveToken = async () => {
    const check = validateHuggingFaceToken(draft);
    if (check.error) {
      setError(check.error);
      return;
    }
    const saved = await put({ huggingfaceToken: draft.trim() }, 'save');
    if (!saved) return;
    setDraft('');
    if (saved.huggingfaceTokenSet) {
      setEditing(false);
      setNotice('Token saved.');
    } else {
      setError("The server didn't store the token.");
    }
  };

  const removeToken = async () => {
    const saved = await put({ huggingfaceTokenSet: false }, 'remove');
    if (!saved) return;
    setDraft('');
    setEditing(true);
    if (!saved.huggingfaceTokenSet) setNotice('Token removed.');
  };

  return (
    <div className="lc-token">
      <div className="lc-token-state" data-set={tokenSet || undefined}>
        <span className="lc-dot" aria-hidden="true" />
        {tokenSet ? 'Token saved' : 'No token saved'}
      </div>
      {tokenSet && !editing ? (
        <div className="lc-inline-field">
          <button
            type="button"
            className="lc-btn"
            onClick={() => {
              setEditing(true);
              setNotice(null);
            }}
            disabled={busy !== null}
          >
            <KeyRound size={14} />
            Replace token
          </button>
          <button
            type="button"
            className="lc-btn lc-btn-danger"
            onClick={() => void removeToken()}
            disabled={busy !== null}
          >
            {busy === 'remove' && <LoaderCircle size={14} className="lc-spin" />}
            Remove
          </button>
        </div>
      ) : (
        <form
          className="lc-inline-field"
          onSubmit={(e) => {
            e.preventDefault();
            void saveToken();
          }}
        >
          <input
            className={clsx('lc-input lc-mono', error && 'is-invalid')}
            type="password"
            value={draft}
            onChange={(e) => {
              setDraft(e.target.value);
              setError(null);
              setNotice(null);
            }}
            placeholder="hf_…"
            autoComplete="off"
            spellCheck={false}
            aria-label="Hugging Face access token"
            aria-invalid={!!error}
          />
          <button type="submit" className="lc-btn lc-btn-primary" disabled={busy !== null || !draft.trim()}>
            {busy === 'save' && <LoaderCircle size={14} className="lc-spin" />}
            Save token
          </button>
          {tokenSet && (
            <button
              type="button"
              className="lc-btn lc-btn-ghost"
              onClick={() => {
                setDraft('');
                setEditing(false);
                setError(null);
              }}
            >
              Cancel
            </button>
          )}
        </form>
      )}
      {error && <div className="lc-field-error">{error}</div>}
      {!error && warning && <div className="lc-field-warning">{warning}</div>}
      {notice && (
        <div className="lc-test-result is-ok" role="status">
          <span className="lc-test-dot" aria-hidden="true" />
          {notice}
        </div>
      )}
    </div>
  );
}

function InstructionsSection({ settings, save }: SectionProps) {
  return (
    <SettingsSection title="Custom instructions">
      <SettingRow
        label="Chat"
        description="Added to the system prompt of every chat — tone, preferences, context about you."
        stacked
      >
        <TextAreaSetting
          value={settings.chatSystemPrompt}
          onCommit={(chatSystemPrompt) => void save({ chatSystemPrompt })}
          placeholder="e.g. Keep answers concise. Use metric units."
          ariaLabel="Custom chat instructions"
        />
      </SettingRow>
      <SettingRow
        label="Code"
        description="Added to the system prompt of every coding session — conventions and workflow rules."
        stacked
      >
        <TextAreaSetting
          value={settings.codeSystemPrompt}
          onCommit={(codeSystemPrompt) => void save({ codeSystemPrompt })}
          placeholder="e.g. Prefer TypeScript. Run the test suite after every change."
          ariaLabel="Custom code instructions"
        />
      </SettingRow>
      <div className="lc-settings-note">
        Project-specific instructions are also read from <code>SOMNUS.md</code>, <code>LOCALCLAUDE.md</code>,{' '}
        <code>AGENTS.md</code> or <code>CLAUDE.md</code> in the project folder.
      </div>
    </SettingsSection>
  );
}

const PLATFORM_NAMES: Record<string, string> = { win32: 'Windows', darwin: 'macOS', linux: 'Linux' };

function AboutSection() {
  const ollama = useApp((s) => s.ollama);
  const [info, setInfo] = useState<AboutInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);
  const [copied, setCopied] = useState(false);
  const desktop = typeof window !== 'undefined' ? window.localClaudeDesktop : undefined;
  const canOpenFolder = typeof desktop?.openPath === 'function';

  useEffect(() => {
    let cancelled = false;
    devtoolsApi.about().then(
      (about) => {
        if (cancelled) return;
        setInfo(about);
        setError(null);
      },
      (e) => {
        if (!cancelled) setError(errorMessage(e));
      },
    );
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!copied) return;
    const timer = setTimeout(() => setCopied(false), 1600);
    return () => clearTimeout(timer);
  }, [copied]);

  const recheck = async () => {
    if (checking) return;
    setChecking(true);
    try {
      await useApp.getState().refreshModels();
    } finally {
      setChecking(false);
    }
  };

  const copyPath = async () => {
    if (!info?.dataDir) return;
    if (await copyText(info.dataDir)) setCopied(true);
    else useApp.getState().addToast('warning', "Couldn't copy to the clipboard.");
  };

  const openFolder = async () => {
    if (!info?.dataDir || !desktop?.openPath) return;
    try {
      await desktop.openPath(info.dataDir);
    } catch (e) {
      useApp.getState().addToast('error', `Couldn't open the folder: ${errorMessage(e)}`);
    }
  };

  const runtime = info
    ? [
        `${PLATFORM_NAMES[info.platform] ?? info.platform}${info.arch ? ` ${info.arch}` : ''}`,
        info.electronVersion ? `Electron ${info.electronVersion}` : info.nodeVersion ? `Node ${info.nodeVersion}` : null,
      ].filter((p): p is string => !!p)
    : [];

  return (
    <>
      <div className="lc-about">
        <LogoMark size={56} className="lc-about-mark" />
        <div className="lc-about-text">
          <div className="lc-eyebrow">Local AI. On your machine.</div>
          <div className="lc-about-name lc-display">{info?.name || PRODUCT_NAME}</div>
          <div className="lc-about-meta">
            <span className="lc-hud-label">Version {info?.version ?? '—'}</span>
            {runtime.map((r) => (
              <span key={r} className="lc-hud-label">
                {r}
              </span>
            ))}
          </div>
        </div>
      </div>

      <SettingsSection title="Data">
        <SettingRow
          label="Data folder"
          description="Sessions, settings, images, Reinforce runs and training data are stored here."
          stacked
        >
          {info ? (
            <>
              <code className="lc-about-path">{info.dataDir}</code>
              <div className="lc-about-actions">
                <button type="button" className="lc-btn lc-btn-sm" onClick={() => void copyPath()}>
                  {copied ? <Check size={13} /> : <Copy size={13} />}
                  {copied ? 'Copied' : 'Copy path'}
                </button>
                {canOpenFolder && (
                  <button type="button" className="lc-btn lc-btn-sm" onClick={() => void openFolder()}>
                    <FolderOpen size={13} />
                    Open folder
                  </button>
                )}
              </div>
            </>
          ) : error ? (
            <div className="lc-field-error">Couldn't load the app details: {error}</div>
          ) : (
            <div className="lc-settings-note">
              <LoaderCircle size={12} className="lc-spin" /> Loading…
            </div>
          )}
        </SettingRow>
      </SettingsSection>

      <LegalSection />

      <SettingsSection
        title="Ollama"
        action={
          <button type="button" className="lc-btn lc-btn-sm" onClick={() => void recheck()} disabled={checking}>
            <RefreshCw size={13} className={checking ? 'lc-spin' : undefined} />
            Check again
          </button>
        }
      >
        <SettingRow label="Status" description={ollama?.url ?? undefined}>
          {ollama ? (
            <div className={clsx('lc-test-result', ollama.ok ? 'is-ok' : 'is-bad')} role="status">
              <span className="lc-test-dot" aria-hidden="true" />
              {ollama.ok ? `Ollama ${ollama.version ?? ''} · online`.replace('  ', ' ') : (ollama.error ?? 'Offline')}
            </div>
          ) : (
            <div className="lc-settings-note">Checking…</div>
          )}
        </SettingRow>
      </SettingsSection>
    </>
  );
}

/** Settings → About → Licence and legal: the short version, plus the full agreement and the open-source notices. */
function LegalSection() {
  const [doc, setDoc] = useState<'eula' | 'notices' | null>(null);
  const [text, setText] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!doc) return;
    let cancelled = false;
    setText(null);
    setError(null);
    devtoolsApi.legal(doc).then(
      (r) => !cancelled && setText(r.text),
      (e) => !cancelled && setError(errorMessage(e)),
    );
    return () => {
      cancelled = true;
    };
  }, [doc]);

  const toggle = (next: 'eula' | 'notices') => setDoc((cur) => (cur === next ? null : next));

  return (
    <SettingsSection title="Licence and legal">
      <div className="lc-settings-note lc-legal-summary">
        <p>
          {PRODUCT_NAME} is free to use under its licence agreement. It is provided <strong>as is, without warranty</strong>. You are
          responsible for how you use it and for what you let it do on your computer: its authors are not liable for misuse, lost data or
          damage. AI answers can be wrong; check them before you rely on them.
        </p>
        <p>Models you download keep their own licences. Open-source parts of the app keep theirs (see the notices).</p>
      </div>
      <div className="lc-about-actions">
        <button type="button" className="lc-btn lc-btn-sm" aria-expanded={doc === 'eula'} onClick={() => toggle('eula')}>
          Licence agreement
        </button>
        <button type="button" className="lc-btn lc-btn-sm" aria-expanded={doc === 'notices'} onClick={() => toggle('notices')}>
          Third-party notices
        </button>
      </div>
      {doc &&
        (error ? (
          <div className="lc-field-error">Couldn't load the document: {error}</div>
        ) : text === null ? (
          <div className="lc-settings-note">
            <LoaderCircle size={12} className="lc-spin" /> Loading…
          </div>
        ) : (
          <pre className="lc-legal-text" tabIndex={0}>
            {text}
          </pre>
        ))}
    </SettingsSection>
  );
}

// ───────────────────────────── building blocks ─────────────────────────────

function SettingsSection({ title, action, children }: { title: string; action?: ReactNode; children: ReactNode }) {
  return (
    <section className="lc-settings-section">
      <div className="lc-settings-section-head">
        <h3>{title}</h3>
        {action}
      </div>
      {children}
    </section>
  );
}

function SettingRow({
  label,
  description,
  stacked = false,
  children,
}: {
  label: string;
  description?: ReactNode;
  stacked?: boolean;
  children: ReactNode;
}) {
  return (
    <div className={clsx('lc-setting-row', stacked && 'is-stacked')}>
      <div className="lc-setting-text">
        <div className="lc-setting-label">{label}</div>
        {description && <div className="lc-setting-desc">{description}</div>}
      </div>
      <div className="lc-setting-control">{children}</div>
    </div>
  );
}

function Segmented<T extends string>({
  value,
  options,
  onChange,
  ariaLabel,
}: {
  value: T;
  options: { value: T; label: string; icon?: ReactNode; title?: string }[];
  onChange: (value: T) => void;
  ariaLabel: string;
}) {
  return (
    <div className="lc-seg-control" role="radiogroup" aria-label={ariaLabel}>
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={o.value === value}
          className={clsx('lc-seg-option', o.value === value && 'is-active')}
          onClick={() => {
            if (o.value !== value) onChange(o.value);
          }}
          title={o.title}
        >
          {o.icon}
          {o.label}
        </button>
      ))}
    </div>
  );
}

function Switch({
  checked,
  onChange,
  label,
  disabled = false,
}: {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: string;
  disabled?: boolean;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      className={clsx('lc-switch', checked && 'is-on')}
      disabled={disabled}
      onClick={() => onChange(!checked)}
    >
      <span className="lc-switch-knob" />
    </button>
  );
}

/**
 * Local draft for a text-like setting. `apply(draft)` validates and saves; it runs on commit (blur / Enter)
 * and when the component unmounts with unsaved edits (e.g. the dialog is closed with Escape).
 */
function useCommittedDraft(value: string, apply: (draft: string) => unknown) {
  const [draft, setDraftState] = useState(value);
  const dirty = useRef(false);
  const latest = useRef({ draft, apply });
  latest.current = { draft, apply };

  useEffect(() => {
    if (!dirty.current) setDraftState(value);
  }, [value]);

  useEffect(
    () => () => {
      if (dirty.current) {
        dirty.current = false;
        latest.current.apply(latest.current.draft);
      }
    },
    [],
  );

  return {
    draft,
    setDraft: (v: string) => {
      dirty.current = true;
      setDraftState(v);
    },
    commit: () => {
      if (!dirty.current) return;
      dirty.current = false;
      latest.current.apply(latest.current.draft);
    },
    markClean: () => {
      dirty.current = false;
    },
    replace: (v: string) => {
      dirty.current = false;
      setDraftState(v);
    },
  };
}

function TextSetting({
  value,
  onCommit,
  validate,
  ariaLabel,
  placeholder,
  mono = false,
  allowEmpty = false,
}: {
  value: string;
  onCommit: (value: string) => void;
  validate?: (value: string) => string | null;
  ariaLabel: string;
  placeholder?: string;
  mono?: boolean;
  /** An empty value is a valid setting (e.g. "use the default") */
  allowEmpty?: boolean;
}) {
  const [error, setError] = useState<string | null>(null);
  const field = useCommittedDraft(value, (draft) => {
    const next = draft.trim();
    const err = next === '' && allowEmpty ? null : (validate?.(next) ?? null);
    setError(err);
    if (!err && next !== value) onCommit(next);
  });
  return (
    <>
      <input
        className={clsx('lc-input', mono && 'lc-mono', error && 'is-invalid')}
        value={field.draft}
        onChange={(e) => field.setDraft(e.target.value)}
        onBlur={field.commit}
        onKeyDown={(e) => {
          if (e.key === 'Enter') {
            e.preventDefault();
            field.commit();
          }
        }}
        placeholder={placeholder}
        spellCheck={false}
        aria-label={ariaLabel}
        aria-invalid={!!error}
      />
      {error && <div className="lc-field-error">{error}</div>}
    </>
  );
}

function TextAreaSetting({
  value,
  onCommit,
  placeholder,
  ariaLabel,
}: {
  value: string;
  onCommit: (value: string) => void;
  placeholder: string;
  ariaLabel: string;
}) {
  const field = useCommittedDraft(value, (draft) => {
    if (draft !== value) onCommit(draft);
  });
  return (
    <textarea
      className="lc-input lc-setting-textarea"
      value={field.draft}
      onChange={(e) => field.setDraft(e.target.value)}
      onBlur={field.commit}
      placeholder={placeholder}
      rows={6}
      aria-label={ariaLabel}
    />
  );
}

function NumberSetting({
  value,
  min,
  max,
  suffix,
  ariaLabel,
  onCommit,
}: {
  value: number;
  min: number;
  max: number;
  suffix?: string;
  ariaLabel: string;
  onCommit: (value: number) => void;
}) {
  const field = useCommittedDraft(String(value), (draft) => {
    const parsed = Math.round(Number(draft.trim()));
    if (!draft.trim() || !Number.isFinite(parsed)) {
      field.replace(String(value));
      return;
    }
    const clamped = Math.min(max, Math.max(min, parsed));
    field.replace(String(clamped));
    if (clamped !== value) onCommit(clamped);
  });
  return (
    <div className="lc-number-field">
      <input
        className="lc-input"
        type="number"
        inputMode="numeric"
        min={min}
        max={max}
        value={field.draft}
        onChange={(e) => field.setDraft(e.target.value)}
        onBlur={field.commit}
        onKeyDown={(e) => {
          if (e.key === 'Enter') {
            e.preventDefault();
            field.commit();
          }
        }}
        aria-label={ariaLabel}
      />
      {suffix && <span className="lc-number-suffix">{suffix}</span>}
    </div>
  );
}

function ThresholdSlider({
  value,
  disabled,
  onCommit,
}: {
  value: number;
  disabled: boolean;
  onCommit: (value: number) => void;
}) {
  const [local, setLocal] = useState(() => Math.round(value * 100));
  const latest = useRef({ local, value, onCommit });
  latest.current = { local, value, onCommit };

  useEffect(() => {
    setLocal(Math.round(value * 100));
  }, [value]);

  const commit = () => {
    const { local: pct, value: current, onCommit: fn } = latest.current;
    const next = pct / 100;
    if (Math.abs(next - current) > 0.0001) fn(next);
  };

  useEffect(() => () => commit(), []); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="lc-slider-field">
      <input
        type="range"
        min={50}
        max={95}
        step={5}
        value={local}
        disabled={disabled}
        onChange={(e) => setLocal(Number(e.target.value))}
        onPointerUp={commit}
        onKeyUp={commit}
        onBlur={commit}
        aria-label="Compaction threshold"
        aria-valuetext={`${local}%`}
      />
      <span className="lc-slider-value">{local}%</span>
    </div>
  );
}
