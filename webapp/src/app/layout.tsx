import type { Metadata, Viewport } from "next";
import { headers } from "next/headers";
import { Fira_Code, JetBrains_Mono, Space_Grotesk } from "next/font/google";
import { AntdRegistry } from "@ant-design/nextjs-registry";
import "antd/dist/reset.css";
import "@/styles/index.css";
import "@/styles/App.scss";
import Providers from "./providers";
import { absoluteImage, absoluteUrl, metadataBaseUrl, site } from "@/lib/seo";

const spaceGrotesk = Space_Grotesk({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  display: "swap",
  variable: "--font-space-grotesk",
});

const firaCode = Fira_Code({
  subsets: ["latin"],
  weight: ["400", "600"],
  display: "swap",
  variable: "--font-fira-code",
});

const jetBrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  weight: ["400", "600"],
  display: "swap",
  variable: "--font-jetbrains-mono",
});

/**
 * Site-wide defaults for the Next.js Metadata API.
 *
 * Pages only need to supply their own `title` (the template below adds the
 * suffix) and description; canonical/social/robots values are per-page so
 * crawlers get an accurate head on the first server response.
 *
 * Values resolve at request time from server env, with the CI-substituted
 * `[{#SEO-...#}]` tokens as the fallback when no env is set.
 */
export function generateMetadata(): Metadata {
  const info = site();
  const title = `${info.name} — ${info.title}`;
  const twitter = info.twitterUser ? `@${info.twitterUser}` : undefined;

  return {
    metadataBase: metadataBaseUrl(),
    title: {
      default: title,
      template: `%s — ${info.name}`,
    },
    description: info.description,
    applicationName: info.name,
    authors: [{ name: info.name, url: absoluteUrl("/") }],
    creator: info.name,
    publisher: info.name,
    icons: {
      icon: [{ url: "/favicon.svg", type: "image/svg+xml" }],
    },
    alternates: { canonical: "/" },
    robots: { index: true, follow: true },
    openGraph: {
      type: "website",
      siteName: info.name,
      title,
      description: info.description,
      url: "/",
      images: [{ url: absoluteImage(info.avatar) }],
    },
    twitter: {
      card: "summary_large_image",
      title,
      description: info.description,
      images: [absoluteImage(info.avatar)],
      site: twitter,
      creator: twitter,
    },
  };
}

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: "#d53a9b",
};

export default async function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  // Reading the request header makes every route dynamic, which is required
  // for nonce-based CSP: Next.js attaches this nonce to its own scripts and
  // our theme bootstrap script needs the same value.
  const nonce = (await headers()).get("x-nonce") ?? undefined;
  const seoInfo = site();

  return (
    <html
      lang="en"
      suppressHydrationWarning
      className={`${spaceGrotesk.variable} ${firaCode.variable} ${jetBrainsMono.variable}`}
    >
      <body>
        <AntdRegistry>
          <Providers seo={seoInfo} nonce={nonce}>
            {children}
          </Providers>
        </AntdRegistry>
      </body>
    </html>
  );
}
