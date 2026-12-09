/**
 * Keyboard helpers: CDP key event details for user passthrough (Input.dispatchKeyEvent needs Windows virtual key
 * codes so default actions like Backspace/Enter/arrows work) and Playwright key-name normalization for the agent.
 */

const CODE_KEYCODES: Record<string, number> = {
  Backspace: 8,
  Tab: 9,
  Enter: 13,
  NumpadEnter: 13,
  ShiftLeft: 16,
  ShiftRight: 16,
  ControlLeft: 17,
  ControlRight: 17,
  AltLeft: 18,
  AltRight: 18,
  Pause: 19,
  CapsLock: 20,
  Escape: 27,
  Space: 32,
  PageUp: 33,
  PageDown: 34,
  End: 35,
  Home: 36,
  ArrowLeft: 37,
  ArrowUp: 38,
  ArrowRight: 39,
  ArrowDown: 40,
  PrintScreen: 44,
  Insert: 45,
  Delete: 46,
  MetaLeft: 91,
  MetaRight: 92,
  ContextMenu: 93,
  NumpadMultiply: 106,
  NumpadAdd: 107,
  NumpadSubtract: 109,
  NumpadDecimal: 110,
  NumpadDivide: 111,
  NumLock: 144,
  ScrollLock: 145,
  Semicolon: 186,
  Equal: 187,
  Comma: 188,
  Minus: 189,
  Period: 190,
  Slash: 191,
  Backquote: 192,
  BracketLeft: 219,
  Backslash: 220,
  BracketRight: 221,
  Quote: 222,
  IntlBackslash: 226,
};

const KEY_KEYCODES: Record<string, number> = {
  Backspace: 8,
  Tab: 9,
  Enter: 13,
  Shift: 16,
  Control: 17,
  Alt: 18,
  AltGraph: 18,
  Pause: 19,
  CapsLock: 20,
  Escape: 27,
  ' ': 32,
  PageUp: 33,
  PageDown: 34,
  End: 35,
  Home: 36,
  ArrowLeft: 37,
  ArrowUp: 38,
  ArrowRight: 39,
  ArrowDown: 40,
  Insert: 45,
  Delete: 46,
  Meta: 91,
  ContextMenu: 93,
  NumLock: 144,
  ScrollLock: 145,
  ';': 186,
  '=': 187,
  ',': 188,
  '-': 189,
  '.': 190,
  '/': 191,
  '`': 192,
  '[': 219,
  '\\': 220,
  ']': 221,
  "'": 222,
};

export interface CdpKeyDetails {
  windowsVirtualKeyCode: number;
  /** Text the key inserts (undefined for non-printing keys) */
  text: string | undefined;
  /** 0 standard, 1 left, 2 right, 3 numpad */
  location: number;
  isKeypad: boolean;
}

/** CDP modifier bits: Alt=1, Ctrl=2, Meta=4, Shift=8. */
export const MODIFIER_ALT = 1;
export const MODIFIER_CTRL = 2;
export const MODIFIER_META = 4;
export const MODIFIER_SHIFT = 8;

export function cdpKeyDetails(key: string, code: string, text: string | undefined, modifiers: number): CdpKeyDetails {
  let keyCode = 0;
  const codeMatch = /^Key([A-Z])$/.exec(code) ?? null;
  const digitMatch = /^Digit([0-9])$/.exec(code) ?? null;
  const numpadMatch = /^Numpad([0-9])$/.exec(code) ?? null;
  const fMatch = /^F([1-9]|1[0-9]|2[0-4])$/.exec(code) ?? /^F([1-9]|1[0-9]|2[0-4])$/.exec(key) ?? null;
  if (codeMatch) keyCode = codeMatch[1].charCodeAt(0);
  else if (digitMatch) keyCode = 48 + Number(digitMatch[1]);
  else if (numpadMatch) keyCode = 96 + Number(numpadMatch[1]);
  else if (fMatch) keyCode = 111 + Number(fMatch[1]);
  else if (CODE_KEYCODES[code] !== undefined) keyCode = CODE_KEYCODES[code];
  else if (KEY_KEYCODES[key] !== undefined) keyCode = KEY_KEYCODES[key];
  else if (key.length === 1) {
    const upper = key.toUpperCase();
    if (/^[A-Z0-9]$/.test(upper)) keyCode = upper.charCodeAt(0);
  }

  const location = /Right$/.test(code) ? 2 : /Left$/.test(code) ? 1 : /^Numpad/.test(code) ? 3 : 0;
  let insert: string | undefined = text;
  if (insert === undefined || insert === '') {
    if (key === 'Enter') insert = '\r';
    else if ([...key].length === 1) insert = key;
    else insert = undefined;
  }
  // Ctrl/Meta shortcuts (Ctrl+A, Ctrl+C) must not also insert their character.
  if (modifiers & (MODIFIER_CTRL | MODIFIER_META)) insert = undefined;
  return { windowsVirtualKeyCode: keyCode, text: insert, location, isKeypad: location === 3 };
}

const MODIFIER_ALIASES: Record<string, string> = {
  ctrl: 'Control',
  control: 'Control',
  ctl: 'Control',
  cmd: 'Meta',
  command: 'Meta',
  meta: 'Meta',
  win: 'Meta',
  windows: 'Meta',
  super: 'Meta',
  alt: 'Alt',
  option: 'Alt',
  opt: 'Alt',
  shift: 'Shift',
  controlormeta: 'ControlOrMeta',
};

const KEY_ALIASES: Record<string, string> = {
  enter: 'Enter',
  return: 'Enter',
  esc: 'Escape',
  escape: 'Escape',
  tab: 'Tab',
  space: 'Space',
  spacebar: 'Space',
  backspace: 'Backspace',
  bksp: 'Backspace',
  del: 'Delete',
  delete: 'Delete',
  ins: 'Insert',
  insert: 'Insert',
  up: 'ArrowUp',
  arrowup: 'ArrowUp',
  down: 'ArrowDown',
  arrowdown: 'ArrowDown',
  left: 'ArrowLeft',
  arrowleft: 'ArrowLeft',
  right: 'ArrowRight',
  arrowright: 'ArrowRight',
  pgup: 'PageUp',
  pageup: 'PageUp',
  pgdn: 'PageDown',
  pgdown: 'PageDown',
  pagedown: 'PageDown',
  home: 'Home',
  end: 'End',
  capslock: 'CapsLock',
  plus: '+',
  minus: '-',
};

/**
 * Normalize a key or chord from a model into Playwright syntax: "ctrl+a" → "Control+a", "enter" → "Enter",
 * "Shift + Tab" → "Shift+Tab", "f5" → "F5". Returns null for empty input.
 */
export function normalizePlaywrightKey(input: unknown): string | null {
  const raw = typeof input === 'string' ? input.trim() : '';
  if (!raw) return null;
  if (raw === '+') return '+';
  // split on "+" but keep a trailing literal "+" (e.g. "Control++")
  const parts: string[] = [];
  let rest = raw;
  if (rest.endsWith('++')) {
    rest = rest.slice(0, -2);
    parts.push(...rest.split('+'), '+');
  } else parts.push(...rest.split('+'));
  const tokens = parts.map((p) => (p === '+' ? '+' : p.trim())).filter((p) => p !== '');
  if (!tokens.length) return null;
  const out = tokens.map((token, i) => {
    const lower = token.toLowerCase();
    const last = i === tokens.length - 1;
    if (!last && MODIFIER_ALIASES[lower]) return MODIFIER_ALIASES[lower];
    if (last && MODIFIER_ALIASES[lower] && tokens.length === 1) return MODIFIER_ALIASES[lower];
    if (KEY_ALIASES[lower]) return KEY_ALIASES[lower];
    if (/^f([1-9]|1[0-9]|2[0-4])$/.test(lower)) return lower.toUpperCase();
    if ([...token].length === 1) return token;
    // KeyA / Digit1 / NumpadEnter style codes and other named keys: capitalize like Playwright's names
    return token.charAt(0).toUpperCase() + token.slice(1);
  });
  return out.join('+');
}
