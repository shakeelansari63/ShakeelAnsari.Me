"use client";

import { useRouter } from "next/navigation";
import { Card, Button, Space, Typography } from "antd";
import { LeftOutlined } from "@ant-design/icons";
import ToolBar from "../components/shared/ToolBar";
import PageFooter from "../components/shared/PageFooter";
import type { LearnChapter } from "../models/types";
import { settings } from "../data/settings";

interface Props {
  subjectId: string;
  subjectTitle: string;
  chapters: LearnChapter[];
}

export default function SubjectPage({
  subjectId,
  subjectTitle,
  chapters,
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
            onClick={() => router.push("/learn")}
            style={{ color: "var(--ant-color-primary)" }}
          >
            Back to Learn
          </Button>
        </div>

        <h1
          className="text-2xl font-bold mb-6"
          style={{ color: "var(--ant-color-text)" }}
        >
          {subjectTitle}
        </h1>

        {chapters.length === 0 ? (
          <div className="text-center py-12">
            <div
              style={{
                fontSize: "3rem",
                color: "var(--ant-color-text-tertiary)",
                marginBottom: 16,
              }}
            >
              📖
            </div>
            <Typography.Title
              level={4}
              style={{ color: "var(--ant-color-text-secondary)" }}
            >
              No chapters yet.
            </Typography.Title>
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            {chapters.map((chapter) => (
              <Card
                key={chapter.id}
                className="glow-card"
                style={{
                  cursor: "pointer",
                  borderRadius: 12,
                  transition: "box-shadow 0.3s",
                }}
                onClick={() =>
                  router.push(`/learn/${subjectId}/${chapter.chapter_id}`)
                }
              >
                <Space>
                  <Typography.Text type="secondary" style={{ fontSize: "0.875rem" }}>
                    {`Topic: ${parseInt(
                      chapter.chapter_id.replace(/^ch(\d+).*$/, "$1"),
                      10,
                    )}`}
                  </Typography.Text>
                  <Typography.Text strong style={{ color: settings.themeColor }}>
                    {chapter.title}
                  </Typography.Text>
                </Space>
              </Card>
            ))}
          </div>
        )}
        <PageFooter />
      </div>
    </>
  );
}
