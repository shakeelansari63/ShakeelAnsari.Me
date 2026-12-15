import type { Metadata } from "next";
import { notFound } from "next/navigation";
import SubjectPage from "@/views/SubjectPage";
import { getLearnSubject, getSubjectChapters, subjectExcerpt } from "@/lib/learn";
import { canonicalPath, buildMetadata } from "@/lib/seo";
import { settings } from "@/data/settings";

export const dynamic = "force-dynamic";

interface RouteProps {
  params: Promise<{ subjectId: string }>;
}

export async function generateMetadata({ params }: RouteProps): Promise<Metadata> {
  const { subjectId } = await params;
  const subject = await getLearnSubject(subjectId);
  if (!subject) {
    return { title: "Learn not found", robots: { index: false, follow: true } };
  }

  return buildMetadata({
    title: `${subject.title} — Learn`,
    description: subjectExcerpt(subject.folder) || undefined,
    path: canonicalPath("/learn", subject.id),
    type: "article",
  });
}

export default async function SubjectRoute({ params }: RouteProps) {
  const { subjectId } = await params;
  if (!settings.showTutorial) notFound();

  const subject = await getLearnSubject(subjectId);
  if (!subject) notFound();

  const chapters = await getSubjectChapters(subject.id);

  return (
    <SubjectPage
      subjectId={subject.id}
      subjectTitle={subject.title}
      chapters={chapters}
    />
  );
}
