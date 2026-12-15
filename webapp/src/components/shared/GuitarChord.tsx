"use client";

import { useMemo } from 'react';
import { parseGuitarChord } from '../../services/guitar';
import GuitarFallback from './GuitarFallback';
import { getGuitarPalette } from './guitarPalette';

interface Props {
  raw: string;
  isLight?: boolean;
}

/**
 * Renders a ```guitar-chord fence as lyric text with chord names sitting
 * directly above the syllable they belong to. Segments wrap naturally on
 * narrow screens. The panel and accent colour mirror `GuitarTab` so both
 * notation fences look like part of the same family.
 */
export default function GuitarChord({ raw, isLight }: Props) {
  const parsed = useMemo(() => parseGuitarChord(raw), [raw]);
  const palette = getGuitarPalette(isLight);

  if (!parsed) {
    return <GuitarFallback raw={raw} label="guitar chord" isLight={isLight} />;
  }

  const hasChords = parsed.segments.some((segment) => segment.chords.length > 0);
  const hasLyrics = parsed.segments.some((segment) => segment.text.trim().length > 0);
  const chords = parsed.segments.flatMap((segment) => segment.chords);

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
        }}
      >
        {hasChords && !hasLyrics ? (
          <div
            className="flex flex-wrap items-center"
            style={{ gap: '0.75rem', lineHeight: 1.4 }}
          >
            {chords.map((chord, index) => (
              <span
                key={`${index}-${chord}`}
                style={{
                  fontWeight: 700,
                  fontSize: '1.08em',
                  color: palette.lyrics,
                }}
              >
                {chord}
              </span>
            ))}
          </div>
        ) : hasChords ? (
          <div
            className="flex flex-wrap items-end"
            style={{ lineHeight: 1.5 }}
          >
            {parsed.segments.map((segment, index) => (
              <span
                key={`${index}-${segment.chords.join('-')}`}
                className="inline-flex flex-col items-start"
              >
                <span
                  aria-hidden={segment.chords.length === 0}
                  style={{
                    minHeight: '1.45em',
                    fontWeight: 700,
                    fontSize: '1.08em',
                    lineHeight: 1.2,
                    color: palette.lyrics,
                    whiteSpace: 'pre',
                  }}
                >
                  {segment.chords.join(' ')}
                </span>
                <span
                  style={{
                    color: palette.text,
                    whiteSpace: 'pre-wrap',
                    minHeight: '1.5em',
                  }}
                >
                  {segment.text || '\u00A0'}
                </span>
              </span>
            ))}
          </div>
        ) : (
          <div
            className="font-semibold"
            style={{
              color: palette.lyrics,
              fontSize: '1.1rem',
              lineHeight: 1.4,
              whiteSpace: 'pre-wrap',
            }}
          >
            {parsed.segments.map((segment) => segment.text).join('')}
          </div>
        )}
      </div>
    </figure>
  );
}
