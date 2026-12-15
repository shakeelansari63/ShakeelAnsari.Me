"use client";

import { useRouter } from "next/navigation";
import { Button, Result } from "antd";
import { HomeOutlined } from "@ant-design/icons";
import ToolBar from "@/components/shared/ToolBar";

export default function NotFoundView() {
  const router = useRouter();

  return (
    <>
      <ToolBar />
      <div className="app-container" style={{ minHeight: "60vh" }}>
        <Result
          status="404"
          title="404"
          subTitle="Page not found"
          extra={
            <Button
              type="primary"
              icon={<HomeOutlined />}
              onClick={() => router.push("/")}
            >
              Go Home
            </Button>
          }
          style={{ textAlign: "center" }}
        />
      </div>
    </>
  );
}
