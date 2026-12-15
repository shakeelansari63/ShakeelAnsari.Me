import type { Metadata } from "next";
import { notFound } from "next/navigation";
import LearnPage from "@/views/LearnPage";
import { getLearnSubjects } from "@/lib/learn";
import { buildMetadata, site } from "@/lib/seo";
import { settings } from "@/data/settings";

export const dynamic = "force-dynamic";

export function generateMetadata(): Metadata {
  const defaults = site();
  return buildMetadata({
    title: "Learn",
    description: `Tutorials and learning resources by ${defaults.name}.`,
    path: "/learn",
  });
}

export default async function LearnRoute() {
  if (!settings.showTutorial) notFound();

  const subjects = await getLearnSubjects();
  return <LearnPage subjects={subjects} />;
}
