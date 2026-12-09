import { Component, type ErrorInfo, type ReactNode } from 'react';

export interface SectionErrorBoundaryProps {
  /** What failed, e.g. "LIVE dashboard" */
  label: string;
  /** Changing the key resets the boundary (e.g. the run id) */
  resetKey?: string | number | null;
  children: ReactNode;
}

interface State {
  error: Error | null;
  resetKey: string | number | null | undefined;
}

/**
 * Keeps a crash inside one Reinforce view from unmounting the whole app: shows the error with RETRY, and resets when
 * `resetKey` changes.
 */
export class SectionErrorBoundary extends Component<SectionErrorBoundaryProps, State> {
  state: State = { error: null, resetKey: this.props.resetKey };

  static getDerivedStateFromError(error: unknown): Partial<State> {
    return { error: error instanceof Error ? error : new Error(String(error)) };
  }

  static getDerivedStateFromProps(props: SectionErrorBoundaryProps, state: State): Partial<State> | null {
    if (props.resetKey !== state.resetKey) return { error: null, resetKey: props.resetKey };
    return null;
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error(`[reinforce] ${this.props.label} crashed`, error, info.componentStack);
  }

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    return (
      <div className="lc-rf-crash" role="alert">
        <span className="lc-rf-eyebrow is-danger">{this.props.label} failed to render</span>
        <p className="lc-rf-crash-message">{error.message || 'Unknown error'}</p>
        <button type="button" className="lc-rf-btn lc-rf-btn-sm" onClick={() => this.setState({ error: null })}>
          Retry
        </button>
      </div>
    );
  }
}
