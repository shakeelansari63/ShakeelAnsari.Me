"use client";

import { Button } from 'antd';
import { DoubleLeftOutlined, DoubleRightOutlined } from '@ant-design/icons';
import type { CSSProperties } from 'react';
import type { ChapterLink } from '../../services/api';

interface Props {
  prev: ChapterLink | null;
  next: ChapterLink | null;
  onNavigate: (chapterId: string) => void;
}

const buttonStyle: CSSProperties = {
  height: 'auto',
  maxWidth: '100%',
  padding: '0.5rem 0.75rem',
  whiteSpace: 'normal',
  color: 'var(--ant-color-primary)',
  fontWeight: 600,
  lineHeight: 1.35,
};

/**
 * Previous / next chapter bar shown just above the page footer: one row with
 * the two chapters pushed to opposite corners. Titles clamp to two lines so a
 * long chapter name can never stretch the row beyond the content width.
 */
export default function ChapterNavigation({ prev, next, onNavigate }: Props) {
  if (!prev && !next) return null;

  return (
    <nav
      aria-label="Chapter navigation"
      className="mt-10 flex items-center justify-between gap-4"
    >
      <div className="min-w-0 flex-1">
        {prev && (
          <Button
            type="text"
            aria-label={`Previous chapter: ${prev.title}`}
            onClick={() => onNavigate(prev.chapter_id)}
            style={buttonStyle}
          >
            <span className="inline-flex max-w-full items-start gap-2">
              <DoubleLeftOutlined style={{ marginTop: 4 }} />
              <span className="line-clamp-2 min-w-0 whitespace-normal text-left">
                {prev.title}
              </span>
            </span>
          </Button>
        )}
      </div>
      <div className="min-w-0 flex-1 text-right">
        {next && (
          <Button
            type="text"
            aria-label={`Next chapter: ${next.title}`}
            onClick={() => onNavigate(next.chapter_id)}
            style={{ ...buttonStyle, textAlign: 'right' }}
          >
            <span className="inline-flex max-w-full items-start gap-2">
              <span className="line-clamp-2 min-w-0 whitespace-normal text-right">
                {next.title}
              </span>
              <DoubleRightOutlined style={{ marginTop: 4 }} />
            </span>
          </Button>
        )}
      </div>
    </nav>
  );
}
