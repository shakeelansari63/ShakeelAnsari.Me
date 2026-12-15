"use client";

import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { ThemeProvider as NextThemesProvider, useTheme as useNextTheme } from "next-themes";

type ThemeMode = "light" | "dark";

interface ThemeContextType {
  theme: ThemeMode;
  toggleTheme: () => void;
  setTheme: (theme: ThemeMode) => void;
}

const ThemeContext = createContext<ThemeContextType | undefined>(undefined);

/**
 * Theme store.
 *
 * The previous SPA owned this in React state built from `localStorage`. Here
 * `next-themes` owns it so the theme applies before hydration (the inline
 * bootstrap script it injects runs in <head>), which avoids both the flash and
 * the hydration mismatch React would otherwise report.
 *
 * It writes `class="dark"` and `data-theme` on <html>, matching the selectors
 * the stylesheet already uses.
 */
export function ThemeProvider({
  children,
  nonce,
}: {
  children: ReactNode;
  nonce?: string;
}) {
  return (
    <NextThemesProvider
      attribute={["class", "data-theme"]}
      defaultTheme="system"
      enableSystem
      storageKey="theme"
      nonce={nonce}
    >
      <ThemeBridge>{children}</ThemeBridge>
    </NextThemesProvider>
  );
}

function ThemeBridge({ children }: { children: ReactNode }) {
  const { resolvedTheme, setTheme } = useNextTheme();
  // During hydration `next-themes` can already resolve "dark" from
  // localStorage/matchMedia while the server rendered "light". Staying on
  // light until mounted keeps the first client render identical to the server
  // markup; the theme switches immediately after in the same frame.
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);
  const theme: ThemeMode =
    mounted && resolvedTheme === "dark" ? "dark" : "light";

  return (
    <ThemeContext.Provider
      value={{
        theme,
        setTheme,
        toggleTheme: () => setTheme(theme === "dark" ? "light" : "dark"),
      }}
    >
      {children}
    </ThemeContext.Provider>
  );
}

export function useTheme() {
  const context = useContext(ThemeContext);
  if (!context) {
    throw new Error("useTheme must be used within a ThemeProvider");
  }
  return context;
}
