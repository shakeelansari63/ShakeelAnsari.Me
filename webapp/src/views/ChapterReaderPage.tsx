"use client";

import { useRouter } from "next/navigation";
import { Button } from "antd";
import { LeftOutlined } from "@ant-design/icons";
import ToolBar from "../components/shared/ToolBar";
import MarkdownRenderer from "../components/shared/MarkdownRenderer";
import PageFooter from "../components/shared/PageFooter";
import ChapterNavigation from "../components/Learn/ChapterNavigation";
import type { ChapterContent } from "../services/api";

interface Props {
  subjectId: string;
  subjectTitle: string;
  data: ChapterContent;
}

export default function ChapterReaderPage({
  subjectId,
  subjectTitle,
  data,
}: Props) {
  const router = useRouter();

  return (
    <>
      <ToolBar />
      <div className="app-container">
        <div className="mb-6">
          <Button
            type="text"
            icon={<LeftOutlined />}
            onClick={() => router.push(`/learn/${subjectId}`)}
            style={{ color: "var(--ant-color-primary)" }}
          >
            Back to Subject
          </Button>
        </div>

        <article>
          <h1
            className="text-2xl md:text-3xl font-bold mb-6"
            style={{ color: "var(--ant-color-primary)" }}
          >
            {`${data.title} — ${subjectTitle}`}
          </h1>
          <MarkdownRenderer content={data.content} />
          <ChapterNavigation
            prev={data.prev}
            next={data.next}
            onNavigate={(id) => router.push(`/learn/${subjectId}/${id}`)}
          />
          <PageFooter style={{ marginTop: 8, paddingTop: 0 }} />
        </article>
      </div>
    </>
  );
}
