import type { Metadata } from "next";
import NotFoundView from "@/components/shared/NotFoundView";

export const metadata: Metadata = {
  title: "404",
  description: "Page not found.",
  robots: { index: false, follow: true },
};

export default function NotFound() {
  return <NotFoundView />;
}
