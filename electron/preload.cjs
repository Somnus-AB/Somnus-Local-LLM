// LocalClaude desktop preload (SPEC.md §12). Runs sandboxed with contextIsolation, so it may only use the
// `electron` renderer modules. Exposes the `window.localClaudeDesktop` bridge declared in src/web/desktop.d.ts.

'use strict';

const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('localClaudeDesktop', {
  platform: process.platform,

  /** Native folder picker. Resolves to the chosen absolute path, or null if cancelled. */
  pickFolder() {
    return ipcRenderer.invoke('lc:pick-folder').then((result) => (typeof result === 'string' ? result : null));
  },

  /**
   * Open an http(s)/mailto URL in the user's default browser / mail client.
   * @param {string} url
   */
  openExternal(url) {
    return ipcRenderer.invoke('lc:open-external', String(url)).then(() => undefined);
  },
});
