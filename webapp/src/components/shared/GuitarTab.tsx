"use client";

import { Fragment, useMemo } from 'react';
import { buildTabLines, parseGuitarTab } from '../../services/guitar';
import GuitarFallback from './GuitarFallback';
import { getGuitarPalette } from './guitarPalette';

interface Props {
  raw: string;
  isLight?: boolean;
}

/**
 * Renders a ```guitar-tab fence as six labelled tablature lines with the
 * lyric line above them. Wide tabs scroll horizontally instead of wrapping,
 * which would break column alignment.
 */
export default function GuitarTab({ raw, isLight }: Props) {
  const parsed = useMemo(() => parseGuitarTab(raw), [raw]);
  const rendered = useMemo(() => (parsed ? buildTabLines(parsed) : null), [parsed]);
  const palette = getGuitarPalette(isLight);

  if (!parsed || !rendered) {
    return <GuitarFallback raw={raw} label="guitar tab" isLight={isLight} />;
  }

  return (
    <figure
      className="my-4"
      style={{ margin: '1.25rem 0' }}
    >
      <div
        className="rounded-lg"
        style={{
          padding: '0.85rem 1rem',
          background: palette.panelBg,
          border: `1px solid ${palette.panelBorder}`,
          // Horizontal scroll only: with `overflow-x: auto` the `visible`
          // overflow-y computes to `auto`, and the tight 0.9 line-height makes
          // Chrome count the glyph ink as overflow — producing a stray 1-2px
          // vertical scroll. Pin overflow-y to `hidden`; the panel padding is
          // larger than the ink overshoot, so nothing gets clipped.
          overflowX: 'auto',
          overflowY: 'hidden',
        }}
        tabIndex={0}
        aria-label="Guitar tablature"
      >
        {parsed.lyrics && (
          <div
            className="font-semibold"
            style={{
              color: palette.lyrics,
              fontSize: '1.1rem',
              lineHeight: 1.4,
              marginBottom: '0.55rem',
              whiteSpace: 'pre-wrap',
            }}
          >
            {parsed.lyrics}
          </div>
        )}
        <pre
          style={{
            margin: 0,
            // Ant Design's reset sets `pre { overflow: auto }`, which turns the
            // tab lines into their own scroll box; with the tight line-height
            // that produced a 1-2px vertical scroll inside the pre while the
            // lyrics above stayed put. Let the panel wrapper own scrolling.
            overflow: 'visible',
            whiteSpace: 'pre',
            fontSize: '0.85rem',
            lineHeight: 0.9,
            color: palette.text,
            fontFamily:
              "var(--font-jetbrains-mono), ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
          }}
        >
          {rendered.rows.map((row, rowIndex) => (
            <Fragment key={row.string}>
              {rowIndex > 0 && '\n'}
              {row.tokens.map((token, index) =>
                token.kind === 'plain' ? (
                  <span key={index}>{token.text}</span>
                ) : (
                  <span
                    key={index}
                    style={{
                      color: palette.strings[row.string],
                      fontWeight: 600,
                    }}
                  >
                    {token.text}
                  </span>
                ),
              )}
            </Fragment>
          ))}
        </pre>
      </div>
    </figure>
  );
}
