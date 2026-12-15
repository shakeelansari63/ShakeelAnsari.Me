import type { Metadata } from "next";
import { notFound } from "next/navigation";
import ProductPage from "@/views/ProductPage";
import JsonLd from "@/components/seo/JsonLd";
import { productMeta, rewriteProductImageUrls } from "@/lib/content";
import {
  absoluteImage,
  absoluteUrl,
  canonicalPath,
  jsonLdProduct,
  buildMetadata,
} from "@/lib/seo";
import { settings } from "@/data/settings";

export const dynamic = "force-dynamic";

interface RouteProps {
  params: Promise<{ id: string }>;
}

export async function generateMetadata({ params }: RouteProps): Promise<Metadata> {
  const { id } = await params;
  const meta = productMeta(id);
  if (!meta) {
    return { title: "Product not found", robots: { index: false, follow: true } };
  }

  return buildMetadata({
    title: meta.title,
    description: meta.description,
    path: canonicalPath("/product", meta.id),
    type: "website",
    image: meta.image,
    keywords: meta.tags,
  });
}

export default async function ProductRoute({ params }: RouteProps) {
  const { id } = await params;
  if (!settings.showExpo) notFound();

  const meta = productMeta(id);
  if (!meta) notFound();

  const product = {
    title: meta.title,
    excerpt: meta.description,
    image: meta.image,
    tags: meta.tags,
    content: rewriteProductImageUrls(meta.content, meta.id),
  };

  const canonical = absoluteUrl(canonicalPath("/product", meta.id));

  return (
    <>
      <JsonLd
        data={jsonLdProduct({
          title: meta.title,
          excerpt: meta.description,
          image: meta.image ? absoluteImage(meta.image) : "",
          tags: meta.tags,
          canonical,
        })}
      />
      <ProductPage product={product} />
    </>
  );
}
