import { listDirectories, productMeta, productsDir, isFile } from "./content";
import path from "node:path";
import type { ProductMeta } from "./content";

/** Products are folder-based: `products/<id>/index.md` (+ `images/`). */
export function listProductIds(): string[] {
  return listDirectories(productsDir()).filter((id) =>
    isFile(path.join(productsDir(), id, "index.md")),
  );
}

export function listProducts(): ProductMeta[] {
  const products: ProductMeta[] = [];
  for (const id of listProductIds()) {
    const meta = productMeta(id);
    if (meta) products.push(meta);
  }
  return products;
}
