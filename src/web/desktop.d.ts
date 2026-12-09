export {};

declare global {
  interface Window {
    /** Present only when running inside the Electron shell (electron/preload.cjs) */
    localClaudeDesktop?: {
      platform: string;
      /** Native folder picker; resolves null if cancelled */
      pickFolder(): Promise<string | null>;
      openExternal(url: string): Promise<void>;
      /** Opens a local folder/file with the OS shell (Electron `shell.openPath`); absent in older desktop builds */
      openPath?(path: string): Promise<void>;
    };
  }
}
