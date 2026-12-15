"use client";

import { useRouter } from "next/navigation";
import { Button } from "antd";
import { LeftOutlined } from "@ant-design/icons";
import ToolBar from "../components/shared/ToolBar";
import MarkdownRenderer from "../components/shared/MarkdownRenderer";
import PageFooter from "../components/shared/PageFooter";
import type { ProductContent } from "../services/api";

interface Props {
  product: ProductContent;
}

export default function ProductPage({ product }: Props) {
  const router = useRouter();

  return (
    <>
      <ToolBar />
      <div className="app-container">
        <div className="mb-6">
          <Button
            type="text"
            icon={<LeftOutlined />}
            onClick={() => router.push("/expo")}
            style={{ color: "var(--ant-color-primary)" }}
          >
            Back to Expo
          </Button>
        </div>

        <article>
          <h1
            className="text-2xl md:text-3xl font-bold mb-6"
            style={{ color: "var(--ant-color-primary)" }}
          >
            {product.title}
          </h1>
          <MarkdownRenderer content={product.content} />
          <PageFooter />
        </article>
      </div>
    </>
  );
}
