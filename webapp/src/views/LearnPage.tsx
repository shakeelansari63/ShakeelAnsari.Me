"use client";

import { useRouter } from "next/navigation";
import { Card, Skeleton, Row, Col, Typography } from "antd";
import ToolBar from "../components/shared/ToolBar";
import PageFooter from "../components/shared/PageFooter";
import type { LearnSubject } from "../models/types";

interface Props {
  subjects: LearnSubject[];
}

export default function LearnPage({ subjects }: Props) {
  const router = useRouter();
  const { Title } = Typography;

  return (
    <>
      <ToolBar />
      <div className="app-container">
        <Title level={2} className="mb-6" style={{ color: "var(--ant-color-text)" }}>
          Learn
        </Title>

        {subjects.length === 0 ? (
          <div className="text-center py-12">
            <div
              style={{
                fontSize: "3rem",
                color: "var(--ant-color-text-tertiary)",
                marginBottom: 16,
              }}
            >
              📚
            </div>
            <Title level={4} style={{ color: "var(--ant-color-text-secondary)" }}>
              No subjects available yet.
            </Title>
          </div>
        ) : (
          <Row gutter={[24, 32]} style={{ rowGap: 32 }}>
            {subjects.map((subject) => (
              <Col key={subject.id} xs={24} md={12} lg={8}>
                <Card
                  className="glow-card"
                  cover={
                    <img
                      src={`/api/learn/images/${subject.folder}/${subject.thumbnail}`}
                      alt={subject.title}
                      style={{
                        width: "100%",
                        aspectRatio: "16/9",
                        objectFit: "contain",
                        background: "var(--ant-color-bg-container)",
                      }}
                      loading="lazy"
                    />
                  }
                  style={{
                    borderRadius: 12,
                    height: "100%",
                    cursor: "pointer",
                    transition: "box-shadow 0.3s",
                  }}
                  onClick={() => router.push(`/learn/${subject.id}`)}
                >
                  <Card.Meta
                    title={
                      <Title level={4} style={{ color: "var(--ant-color-primary)" }}>
                        {subject.title}
                      </Title>
                    }
                  />
                </Card>
              </Col>
            ))}
          </Row>
        )}
        <PageFooter />
      </div>
    </>
  );
}
