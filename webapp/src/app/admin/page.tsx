import type { Metadata } from "next";
import AdminPage from "@/views/AdminPage";
import { buildMetadata } from "@/lib/seo";

export function generateMetadata(): Metadata {
  return buildMetadata({
    title: "Admin",
    path: "/admin",
    robots: "noindex, nofollow",
  });
}

export default function AdminRoute() {
  return <AdminPage />;
}
