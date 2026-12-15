import type { Metadata } from "next";
import { notFound } from "next/navigation";
import ChapterReaderPage from "@/views/ChapterReaderPage";
import JsonLd from "@/components/seo/JsonLd";
import {
  chapterExcerpt,
  getChapterContent,
  getLearnSubject,
} from "@/lib/learn";
import {
  absoluteUrl,
  canonicalPath,
  jsonLdLearningResource,
  buildMetadata,
  site,
} from "@/lib/seo";
import { settings } from "@/data/settings";

export const dynamic = "force-dynamic";

interface RouteProps {
  params: Promise<{ subjectId: string; chapterId: string }>;
}

export async function generateMetadata({ params }: RouteProps): Promise<Metadata> {
  const { subjectId, chapterId } = await params;
  const data = await getChapterContent(subjectId, chapterId);
  if (!data) {
    return { title: "Chapter not found", robots: { index: false, follow: true } };
  }

  return buildMetadata({
    title: data.title,
    description:
      chapterExcerpt(data.content) ||
      `${data.title} — learning resources by ${site().name}.`,
    path: canonicalPath("/learn", subjectId, chapterId),
    type: "article",
  });
}

export default async function ChapterRoute({ params }: RouteProps) {
  const { subjectId, chapterId } = await params;
  if (!settings.showTutorial) notFound();

  const [data, subject] = await Promise.all([
    getChapterContent(subjectId, chapterId),
    getLearnSubject(subjectId),
  ]);
  if (!data || !subject) notFound();

  const canonical = absoluteUrl(
    canonicalPath("/learn", subjectId, chapterId),
  );

  return (
    <>
      <JsonLd
        data={jsonLdLearningResource({
          title: data.title,
          excerpt: chapterExcerpt(data.content),
          canonical,
        })}
      />
      <ChapterReaderPage
        subjectId={subject.id}
        subjectTitle={subject.title}
        data={data}
      />
    </>
  );
}
