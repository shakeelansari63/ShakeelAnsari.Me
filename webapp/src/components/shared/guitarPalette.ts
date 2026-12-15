import type { GuitarString } from '../../services/guitar';

/**
 * Theme-aware colours for the guitar notation components.
 *
 * The app does not enable Ant Design CSS variables, so `var(--ant-color-*)`
 * resolves to nothing. Using explicit colours (same approach as the `td` and
 * `blockquote` renderers) guarantees readable contrast in both themes.
 */
export interface GuitarPalette {
  text: string;
  muted: string;
  panelBg: string;
  panelBorder: string;
  error: string;
  /** Matches the Markdown `**bold**` colour so tab lyrics read the same. */
  lyrics: string;
  /** Per-string colours for the string label and its note labels. */
  strings: Record<GuitarString, string>;
}

export function getGuitarPalette(isLight?: boolean): GuitarPalette {
  if (isLight) {
    return {
      text: '#1a1a2e',
      muted: 'rgba(26, 26, 46, 0.65)',
      panelBg: 'rgba(0, 0, 0, 0.04)',
      panelBorder: 'rgba(0, 0, 0, 0.12)',
      error: '#b91c1c',
      lyrics: '#ea580c',
      strings: {
        e: '#dc2626',
        B: '#c2410c',
        G: '#a16207',
        D: '#15803d',
        A: '#1d4ed8',
        E: '#7e22ce',
      },
    };
  }

  return {
    text: '#e6e6e6',
    muted: 'rgba(230, 230, 230, 0.7)',
    panelBg: 'rgba(255, 255, 255, 0.06)',
    panelBorder: 'rgba(255, 255, 255, 0.16)',
    error: '#f87171',
    lyrics: '#fdba74',
    strings: {
      e: '#f87171',
      B: '#fb923c',
      G: '#facc15',
      D: '#4ade80',
      A: '#60a5fa',
      E: '#c084fc',
    },
  };
}
