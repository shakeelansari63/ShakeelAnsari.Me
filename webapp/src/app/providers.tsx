"use client";

import "@ant-design/v5-patch-for-react-19";

import { ConfigProvider, theme } from "antd";
import { useTheme, ThemeProvider } from "@/context/ThemeContext";
import { SeoProvider } from "@/context/SeoContext";
import ThemeWrapper from "@/components/ThemeWrapper";
import ScrollShrink from "@/components/shared/ScrollShrink";
import ScrollToTop from "@/components/shared/ScrollToTop";
import { settings } from "@/data/settings";
import type { SiteInfo } from "@/lib/seo";

/**
 * Client-side providers.
 *
 * Mirrors the old `ui/src/main.tsx`: AntD theme tokens, the light/dark store,
 * the body background wrapper, and the two scroll behaviours that used to sit
 * in `App.tsx`.
 */
export default function Providers({
  children,
  seo,
  nonce,
}: {
  children: React.ReactNode;
  seo: SiteInfo;
  nonce?: string;
}) {
  return (
    <SeoProvider value={seo}>
      <ThemeProvider nonce={nonce}>
        <ThemedApp>{children}</ThemedApp>
      </ThemeProvider>
    </SeoProvider>
  );
}

function ThemedApp({ children }: { children: React.ReactNode }) {
  const { theme: themeMode } = useTheme();

  return (
    <ConfigProvider
      theme={{
        algorithm:
          themeMode === "dark" ? theme.darkAlgorithm : theme.defaultAlgorithm,
        token: {
          colorPrimary: settings.themeColor,
          colorSuccess: "#52c41a",
          colorWarning: "#faad14",
          colorError: "#ff4d4f",
          colorInfo: "#1890ff",
          borderRadius: 8,
          fontFamily:
            "var(--font-space-grotesk), -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif",
          fontSize: 14,
        },
        components: {
          Button: {
            controlHeight: 36,
            fontWeight: 500,
          },
          Card: {
            borderRadiusLG: 12,
            boxShadow: "0 2px 8px rgba(0, 0, 0, 0.08)",
            boxShadowSecondary: "0 4px 16px rgba(0, 0, 0, 0.12)",
          },
          Layout: {
            headerBg: "transparent",
            siderBg: "transparent",
          },
          Input: {
            borderRadius: 8,
            controlHeight: 36,
          },
          Select: {
            borderRadius: 8,
            controlHeight: 36,
          },
          Table: {
            borderRadius: 8,
            headerBg: "transparent",
            rowHoverBg: "transparent",
          },
          Modal: {
            borderRadiusLG: 12,
            contentBg: "transparent",
          },
          Drawer: {
            borderRadiusLG: 12,
          },
          Tag: {
            borderRadius: 6,
            fontSize: 12,
          },
          Breadcrumb: {
            itemColor: "rgba(0, 0, 0, 0.65)",
          },
          Pagination: {
            itemBg: "transparent",
            itemActiveBg: settings.themeColor,
          },
          Skeleton: {
            colorFill:
              themeMode === "dark"
                ? "rgba(255, 255, 255, 0.08)"
                : "rgba(0, 0, 0, 0.06)",
            colorFillContent:
              themeMode === "dark"
                ? "rgba(255, 255, 255, 0.14)"
                : "rgba(0, 0, 0, 0.1)",
          },
        },
      }}
    >
      <ThemeWrapper>
        <ScrollShrink />
        <ScrollToTop />
        <div className="app-layout">{children}</div>
      </ThemeWrapper>
    </ConfigProvider>
  );
}
