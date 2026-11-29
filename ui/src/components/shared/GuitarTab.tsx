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
        className="overflow-x-auto rounded-lg"
        style={{
          padding: '0.85rem 1rem',
          background: palette.panelBg,
          border: `1px solid ${palette.panelBorder}`,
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
            whiteSpace: 'pre',
            fontSize: '0.85rem',
            lineHeight: 1.55,
            color: palette.text,
            fontFamily:
              "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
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
