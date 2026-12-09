import { memo, type ReactNode } from 'react';
import { CopyButton } from './CopyButton';

export interface CodeBlockProps {
  /** Fence info language (e.g. "ts"), null when none */
  language: string | null;
  /** Raw code text (used for copy, and rendered when no highlighted children are given) */
  code: string;
  /** Highlighted `<code>` element produced by react-markdown/rehype-highlight */
  children?: ReactNode;
}

const LABELS: Record<string, string> = {
  js: 'javascript',
  jsx: 'jsx',
  mjs: 'javascript',
  cjs: 'javascript',
  ts: 'typescript',
  mts: 'typescript',
  py: 'python',
  sh: 'bash',
  ps1: 'powershell',
  pwsh: 'powershell',
  bat: 'batch',
  cmd: 'batch',
  yml: 'yaml',
  md: 'markdown',
  rs: 'rust',
  rb: 'ruby',
  cs: 'c#',
  kt: 'kotlin',
};

export const CodeBlock = memo(function CodeBlock({ language, code, children }: CodeBlockProps) {
  const lang = language ? language.toLowerCase() : null;
  const label = lang ? (LABELS[lang] ?? lang) : 'text';
  return (
    <div className="lc-code">
      <div className="lc-code-header">
        <span className="lc-code-lang">{label}</span>
        <CopyButton text={code} label="Copy code" showLabel />
      </div>
      <pre className="lc-code-pre">{children ?? <code>{code}</code>}</pre>
    </div>
  );
});
