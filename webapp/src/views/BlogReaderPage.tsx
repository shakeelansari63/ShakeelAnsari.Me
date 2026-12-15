"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { Button } from "antd";
import { LeftOutlined } from "@ant-design/icons";
import ToolBar from "../components/shared/ToolBar";
import ArticleHeader from "../components/BlogReader/ArticleHeader";
import ArticleContent from "../components/BlogReader/ArticleContent";
import AlsoReadSection from "../components/BlogReader/AlsoReadSection";
import PageFooter from "../components/shared/PageFooter";
import { fetchBlogStats, likeBlog, recordBlogView } from "../services/api";
import type { BlogStats } from "../services/api";
import type { BlogPost } from "../models/types";

interface Props {
  post: BlogPost;
  content: string | null;
  related: BlogPost[];
}

export default function BlogReaderPage({ post, content, related }: Props) {
  const router = useRouter();
  const id = post.id;
  const [stats, setStats] = useState<BlogStats>({
    views: post.views,
    likes: post.likes,
  });
  const [liking, setLiking] = useState(false);

  useEffect(() => {
    fetchBlogStats(id).then(setStats);
    recordBlogView(id).then((res) => {
      if (res?.views !== undefined) {
        setStats((s) => ({ ...s, views: res.views }));
      } else {
        fetchBlogStats(id).then(setStats);
      }
    });
  }, [id]);

  return (
    <>
      <ToolBar />
      <div className="app-container">
        <div className="mb-6">
          <Button
            type="text"
            icon={<LeftOutlined />}
            onClick={() => router.push("/blog")}
            style={{ color: "var(--ant-color-primary)" }}
          >
            Back to Blogs
          </Button>
        </div>
        <article>
          <ArticleHeader
            post={post}
            stats={stats}
            liking={liking}
            onLike={async () => {
              setLiking(true);
              const res = await likeBlog(id);
              if (res) {
                setStats((s) => ({ ...s, likes: res.likes, liked: res.liked }));
              }
              setLiking(false);
            }}
          />
          {content ? <ArticleContent content={content} /> : null}
          <AlsoReadSection posts={related} />
          <PageFooter />
        </article>
      </div>
    </>
  );
}
