"use client";

import { getGuitarPalette } from './guitarPalette';

interface Props {
  raw: string;
  label: string;
  isLight?: boolean;
}

/**
 * Shown when a guitar notation fence cannot be parsed. Displays the raw block
 * instead of crashing so the author immediately sees the typo.
 */
export default function GuitarFallback({ raw, label, isLight }: Props) {
  const palette = getGuitarPalette(isLight);

  return (
    <div
      className="my-4 rounded-lg"
      style={{
        margin: '1rem 0',
        padding: '0.85rem 1rem',
        background: palette.panelBg,
        border: `1px solid ${palette.panelBorder}`,
      }}
    >
      <div
        className="text-sm font-semibold"
        style={{ color: palette.error, marginBottom: '0.4rem' }}
      >
        Could not parse {label}. Showing the raw block.
      </div>
      <pre
        style={{
          margin: 0,
          whiteSpace: 'pre-wrap',
          wordBreak: 'break-word',
          fontSize: '0.8rem',
          lineHeight: 1.6,
          color: palette.muted,
        }}
      >
        {raw}
      </pre>
    </div>
  );
}
