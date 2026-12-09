/** Client-side id helpers. */

const ALPHABET = 'abcdefghijklmnopqrstuvwxyz0123456789';

function randomBytes(length: number): Uint8Array {
  const bytes = new Uint8Array(length);
  const c = globalThis.crypto;
  if (c && typeof c.getRandomValues === 'function') {
    c.getRandomValues(bytes);
  } else {
    for (let i = 0; i < length; i++) bytes[i] = Math.floor(Math.random() * 256);
  }
  return bytes;
}

/** Random lowercase alphanumeric id, optionally prefixed: randomId('t') → "t_k3j9x0q2ma". */
export function randomId(prefix = '', length = 10): string {
  const bytes = randomBytes(Math.max(1, length));
  let out = '';
  for (const b of bytes) out += ALPHABET[b % ALPHABET.length];
  return prefix ? `${prefix}_${out}` : out;
}

/** Id for toasts */
export function toastId(): string {
  return randomId('toast');
}
