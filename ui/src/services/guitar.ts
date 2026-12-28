/**
 * Parsers for the custom guitar notation fences used in Markdown:
 *
 *   ```guitar-tab
 *   lyrics: Happy Birthday To You
 *   tabs: e(0), e(0), e(2), e(0), |, e(5), e(4), |
 *   ```
 *
 *   ```guitar-chord
 *   lyrics: [G]Dekhu Tujhe Main [Em]Ya [C]Dekhun
 *   ```
 *
 * Both parsers are pure functions and never throw. They return `null` when the
 * input is malformed so the UI can fall back to showing the raw block.
 */

export type GuitarString = 'e' | 'B' | 'G' | 'D' | 'A' | 'E';

/** Display order: high e on top, low E at the bottom (standard tab layout). */
export const GUITAR_STRINGS: GuitarString[] = ['e', 'B', 'G', 'D', 'A', 'E'];

export interface TabNote {
  string: GuitarString;
  /** Fret label rendered verbatim: 0, 12, 5/7, 5h7, 7b9, x, ... */
  label: string;
}

export type TabStep =
  | { kind: 'notes'; notes: TabNote[] }
  | { kind: 'rest' }
  | { kind: 'delay' }
  | { kind: 'bar' };

export interface ParsedTab {
  lyrics: string;
  steps: TabStep[];
}

export interface ChordSegment {
  chords: string[];
  text: string;
}

export interface ParsedChord {
  segments: ChordSegment[];
}

/**
 * Reads `key: value` lines from the fence body. Only the first colon splits
 * the line, so lyric text may contain colons.
 */
function extractFields(raw: string): Record<string, string> {
  const fields: Record<string, string> = {};
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const separator = trimmed.indexOf(':');
    if (separator <= 0) continue;
    const key = trimmed.slice(0, separator).trim().toLowerCase();
    const value = trimmed.slice(separator + 1).trim();
    if (key && !(key in fields)) fields[key] = value;
  }
  return fields;
}

/**
 * Splits on `separator` while ignoring separators nested inside parentheses,
 * so a label like `(5,7)` or `5+7` never breaks a step apart.
 */
function splitTopLevel(input: string, separator: string): string[] {
  const parts: string[] = [];
  let depth = 0;
  let current = '';

  for (const char of input) {
    if (char === '(') depth += 1;
    else if (char === ')') depth = Math.max(0, depth - 1);

    if (char === separator && depth === 0) {
      parts.push(current);
      current = '';
    } else {
      current += char;
    }
  }

  parts.push(current);
  return parts;
}

/** `e` is the high string, `E` the low string; everything else is case-insensitive. */
function normalizeString(token: string): GuitarString | null {
  if (token === 'e') return 'e';
  const upper = token.toUpperCase();
  if (upper === 'E' || upper === 'B' || upper === 'G' || upper === 'D' || upper === 'A') {
    return upper as GuitarString;
  }
  return null;
}

const NOTE_PATTERN = /^([A-Za-z])\s*\(([^()]*)\)$/;

interface ParsedNoteToken {
  string: GuitarString;
  labels: string[];
}

/** A `-` (or `_`) label inside a label list inserts a small delay/gap. */
function isDelayLabel(label: string): boolean {
  return label === '-' || label === '_';
}

/**
 * Parses one note token such as `e(0)` or `e(0, 2, 4)`.
 * Commas inside the parentheses mean sequential notes on the same string;
 * a `-` or `_` label among them is a delay placeholder.
 */
function parseNoteToken(token: string): ParsedNoteToken | null {
  const match = NOTE_PATTERN.exec(token);
  if (!match) return null;

  const stringName = normalizeString(match[1]);
  if (!stringName) return null;

  const labels = match[2].split(',').map((label) => label.trim());
  if (!labels.length || labels.some((label) => !label)) return null;

  return { string: stringName, labels };
}

export function parseGuitarTab(raw: string): ParsedTab | null {
  const fields = extractFields(raw);
  const tabsValue = fields.tabs ?? fields.tab;
  if (!tabsValue) return null;

  const steps: TabStep[] = [];

  for (const rawStep of splitTopLevel(tabsValue, ',')) {
    const token = rawStep.trim();
    if (!token) continue;

    if (token === '-' || token === '_') {
      steps.push({ kind: 'rest' });
      continue;
    }
    if (token === '|' || token === '||') {
      steps.push({ kind: 'bar' });
      continue;
    }

    const noteTokens = splitTopLevel(token, '+')
      .map((part) => part.trim())
      .filter(Boolean);
    if (!noteTokens.length) return null;

    const parsedNotes: ParsedNoteToken[] = [];
    for (const noteToken of noteTokens) {
      const parsed = parseNoteToken(noteToken);
      if (!parsed) return null;
      if (parsedNotes.some((note) => note.string === parsed.string)) return null;
      parsedNotes.push(parsed);
    }

    if (parsedNotes.length === 1) {
      // e(0, 2, 4) -> e(0), e(2), e(4); e(4, 5, -, 6) inserts a delay after 5.
      for (const label of parsedNotes[0].labels) {
        if (isDelayLabel(label)) {
          steps.push({ kind: 'delay' });
          continue;
        }
        steps.push({
          kind: 'notes',
          notes: [{ string: parsedNotes[0].string, label }],
        });
      }
      continue;
    }

    // '+' means simultaneous notes on different strings, so each side must
    // hold exactly one note. Mixing a multi-note shorthand with '+' would make
    // the timing ambiguous, so reject it.
    if (parsedNotes.some((note) => note.labels.length !== 1)) return null;
    // A delay has no string of its own, so reject it inside a `+` group.
    if (parsedNotes.some((note) => isDelayLabel(note.labels[0]))) return null;

    steps.push({
      kind: 'notes',
      notes: parsedNotes.map((note) => ({
        string: note.string,
        label: note.labels[0],
      })),
    });
  }

  if (!steps.length) return null;
  return { lyrics: fields.lyrics ?? '', steps };
}

export type TabTokenKind = 'plain' | 'string' | 'note';

export interface TabToken {
  text: string;
  kind: TabTokenKind;
}

export interface TabRow {
  string: GuitarString;
  tokens: TabToken[];
}

export interface RenderedTab {
  lyrics: string;
  /** Plain text lines, kept for tests and simple consumers. */
  lines: string[];
  /** Tokenised lines used to colour string labels and note labels. */
  rows: TabRow[];
}

/**
 * Filler drawn between notes. An em dash is a full-width glyph in a monospace
 * face, so consecutive fillers visually join into one continuous string.
 */
const FILLER = '—';

/**
 * Pads a note label to `width` with spaces plus a single trailing filler.
 * Only the trailing filler is drawn for a note cell, so adjacent notes always
 * have exactly one em dash between them no matter how wide the label is.
 */
function splitCell(
  label: string,
  width: number,
): { left: string; label: string; right: string } {
  // Reserve the trailing filler and one mandatory space on each side.
  const padding = Math.max(0, width - label.length - 3);
  const left = Math.floor(padding / 2) + 1;
  const right = Math.ceil(padding / 2) + 1;
  return {
    left: ' '.repeat(left),
    label,
    right: `${' '.repeat(right)}${FILLER}`,
  };
}

function centerInCell(label: string, width: number): string {
  const padding = Math.max(0, width - label.length);
  const left = Math.floor(padding / 2);
  const right = padding - left;
  return `${FILLER.repeat(left)}${label}${FILLER.repeat(right)}`;
}

export function buildTabLines(parsed: ParsedTab): RenderedTab {
  const longestLabel = parsed.steps.reduce((longest, step) => {
    if (step.kind !== 'notes') return longest;
    return Math.max(longest, ...step.notes.map((note) => note.label.length));
  }, 0);
  // Keep one filler column beyond the label plus the two surrounding spaces,
  // so even the widest label (e.g. adjacent two-digit frets `12 — 14`) still
  // has an em dash between notes instead of collapsing to plain whitespace.
  const cellWidth = Math.max(4, longestLabel + 3);
  // A delay is a partial gap — half a cell (at least one filler) — so a `-`
  // between notes reads as a slight pause rather than a full rest column.
  const delayWidth = Math.max(1, Math.floor(cellWidth / 2));

  const rows: TabRow[] = GUITAR_STRINGS.map((stringName) => {
    const tokens: TabToken[] = [
      { text: stringName, kind: 'string' },
      { text: '|', kind: 'plain' },
    ];

    for (const step of parsed.steps) {
      if (step.kind === 'bar') {
        tokens.push({ text: centerInCell('|', cellWidth), kind: 'plain' });
        continue;
      }
      if (step.kind === 'rest') {
        tokens.push({ text: FILLER.repeat(cellWidth), kind: 'plain' });
        continue;
      }
      if (step.kind === 'delay') {
        tokens.push({ text: FILLER.repeat(delayWidth), kind: 'plain' });
        continue;
      }

      const note = step.notes.find((candidate) => candidate.string === stringName);
      if (!note) {
        tokens.push({ text: FILLER.repeat(cellWidth), kind: 'plain' });
        continue;
      }

      const { left, right } = splitCell(note.label, cellWidth);
      if (left) tokens.push({ text: left, kind: 'plain' });
      tokens.push({ text: note.label, kind: 'note' });
      if (right) tokens.push({ text: right, kind: 'plain' });
    }

    tokens.push({ text: '|', kind: 'plain' });
    return { string: stringName, tokens };
  });

  const lines = rows.map((row) => row.tokens.map((token) => token.text).join(''));
  return { lyrics: parsed.lyrics, lines, rows };
}

export function parseGuitarChord(raw: string): ParsedChord | null {
  const fields = extractFields(raw);
  const lyrics = fields.lyrics;
  if (lyrics === undefined) return null;

  const segments: ChordSegment[] = [];
  let current: ChordSegment = { chords: [], text: '' };
  const marker = /\[([^\]]*)\]/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = marker.exec(lyrics)) !== null) {
    const before = lyrics.slice(lastIndex, match.index);
    const chord = match[1].trim();
    if (!chord) return null;

    if (before) {
      current.text += before;
      segments.push(current);
      current = { chords: [], text: '' };
    } else if (current.text) {
      // Defensive: never attach a chord to text that was already emitted.
      segments.push(current);
      current = { chords: [], text: '' };
    }

    current.chords.push(chord);
    lastIndex = marker.lastIndex;
  }

  current.text += lyrics.slice(lastIndex);
  if (current.text || current.chords.length) segments.push(current);

  if (!segments.length) return null;
  return { segments };
}
