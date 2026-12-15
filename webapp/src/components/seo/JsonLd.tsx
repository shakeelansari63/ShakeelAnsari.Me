import { headers } from "next/headers";
import { serializeJsonLd } from "@/lib/seo";

/**
 * Inline JSON-LD block.
 *
 * `serializeJsonLd` escapes `<` so a string value can never close the script
 * element. The CSP nonce is attached so the block runs under the strict
 * `script-src` policy set in middleware.ts.
 *
 * `suppressHydrationWarning` is required on the script: browsers hide the
 * `nonce` content attribute (`getAttribute("nonce")` returns ""), so React's
 * hydration check sees an empty value while the RSC payload still carries the
 * real nonce. The server-rendered attribute is already correct, so the warning
 * is the only thing that needs suppressing here.
 */
export default async function JsonLd({
  data,
}: {
  data: Record<string, unknown>;
}) {
  const nonce = (await headers()).get("x-nonce") ?? undefined;

  return (
    <script
      type="application/ld+json"
      nonce={nonce}
      suppressHydrationWarning
      dangerouslySetInnerHTML={{ __html: serializeJsonLd(data) }}
    />
  );
}
