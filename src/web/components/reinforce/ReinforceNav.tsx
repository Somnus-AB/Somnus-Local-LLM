import type { ReactNode } from 'react';
import { clsx } from 'clsx';
import { useReinforce } from '../../state/reinforceStore';

export interface ReinforceNavItem {
  label: string;
  title?: string;
  onClick?: () => void;
  /** Rendered as a bordered kind tag (GOAL / LIVE) */
  tag?: boolean;
}

/**
 * Slim top bar of the Reinforce workspace pages: `REINFORCE / …` breadcrumb back to the section home plus a slot for
 * page actions on the right.
 */
export function ReinforceNav({ trail, children }: { trail: ReinforceNavItem[]; children?: ReactNode }) {
  return (
    <nav className="lc-rf-nav" aria-label="Reinforce">
      <ol className="lc-rf-nav-trail">
        <li>
          <button type="button" className="lc-rf-nav-home" onClick={() => useReinforce.getState().showHome()}>
            Reinforce
          </button>
        </li>
        {trail.map((item, i) => {
          const last = i === trail.length - 1;
          return (
            <li key={`${i}:${item.label}`} aria-current={last ? 'page' : undefined}>
              <span className="lc-rf-nav-sep" aria-hidden="true">
                /
              </span>
              {item.onClick ? (
                <button
                  type="button"
                  className={clsx('lc-rf-nav-item', item.tag && 'is-tag')}
                  title={item.title}
                  onClick={item.onClick}
                >
                  {item.label}
                </button>
              ) : (
                <span className={clsx('lc-rf-nav-item', item.tag && 'is-tag', last && 'is-current')} title={item.title}>
                  {item.label}
                </span>
              )}
            </li>
          );
        })}
      </ol>
      {children && <div className="lc-rf-nav-actions">{children}</div>}
    </nav>
  );
}
