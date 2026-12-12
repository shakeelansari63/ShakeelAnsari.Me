import { Helmet } from 'react-helmet-async';
import { useLocation } from 'react-router-dom';
import { seo } from '../../data/seo';

type OgType = 'website' | 'article' | 'product';

interface Props {
  title: string;
  description?: string;
  type?: OgType;
  image?: string;
  robots?: string;
  keywords?: string;
  canonical?: string;
  jsonLd?: Record<string, unknown> | null;
}

function canonicalPath(pathname: string): string {
  if (!pathname || pathname === '/') return '/';
  return pathname.replace(/\/+$/, '') || '/';
}

function absoluteImage(image?: string): string {
  if (!image) return seo.avatarUrl;
  if (/^https?:\/\//i.test(image)) return image;
  if (image.startsWith('/')) return `https://${seo.domain}${image}`;
  return `https://${seo.domain}/${image}`;
}

function serializeJsonLd(jsonLd: Record<string, unknown>): string {
  // Escape `<` so a string value can never close the script element.
  return JSON.stringify(jsonLd).replace(/</g, '\\u003c');
}

/**
 * Single source of truth for client-side head tags.
 *
 * The server renders the same tag set in `api/src/seo-helpers.php`
 * (`seoHead()`) with `data-rh="true"`, so `react-helmet-async` adopts and
 * replaces those tags on mount instead of appending a duplicate set.
 */
export default function SeoHead({
  title,
  description = seo.description,
  type = 'website',
  image,
  robots = 'index, follow',
  keywords,
  canonical,
  jsonLd,
}: Props) {
  const { pathname } = useLocation();
  const url = canonical ?? `https://${seo.domain}${canonicalPath(pathname)}`;
  const imageUrl = absoluteImage(image);

  return (
    <Helmet>
      <title>{title}</title>
      <meta name="description" content={description} />
      <meta name="robots" content={robots} />
      <link rel="canonical" href={url} />
      <meta property="og:title" content={title} />
      <meta property="og:description" content={description} />
      <meta property="og:url" content={url} />
      <meta property="og:type" content={type} />
      <meta property="og:image" content={imageUrl} />
      <meta name="twitter:card" content="summary_large_image" />
      <meta name="twitter:title" content={title} />
      <meta name="twitter:description" content={description} />
      <meta name="twitter:image" content={imageUrl} />
      {keywords ? <meta name="keywords" content={keywords} /> : null}
      {jsonLd ? (
        <script type="application/ld+json">{serializeJsonLd(jsonLd)}</script>
      ) : null}
    </Helmet>
  );
}
