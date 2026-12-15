"use client";

import { useState } from "react";
import { Pagination } from "antd";
import ToolBar from "../components/shared/ToolBar";
import PageFooter from "../components/shared/PageFooter";
import BlogCard from "../components/Blog/BlogCard";
import SkeletonCard from "../components/Blog/SkeletonCard";
import { fetchBlogPosts } from "../services/api";
import type { BlogPost } from "../models/types";
import type { BlogPostsResponse } from "../services/api";

interface Props {
  /** First page rendered on the server so the HTML already lists the posts. */
  initial: BlogPostsResponse;
}

export default function BlogPage({ initial }: Props) {
  const limit = 6;
  const [posts, setPosts] = useState<BlogPost[]>(initial.data);
  const [loading, setLoading] = useState(false);
  const [page, setPage] = useState(initial.page);
  const [totalPages, setTotalPages] = useState(initial.totalPages);

  const changePage = (next: number) => {
    setPage(next);
    setLoading(true);
    fetchBlogPosts(next, limit).then((res) => {
      setPosts(res.data);
      setTotalPages(res.totalPages);
      setLoading(false);
    });
  };

  return (
    <>
      <ToolBar />
      <div className="app-container">
        <h1
          className="text-3xl font-bold mb-6"
          style={{ color: "var(--ant-color-text)" }}
        >
          Blogs
        </h1>
        {loading ? (
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fill, minmax(320px, 1fr))",
              gap: "24px",
            }}
          >
            <SkeletonCard />
            <SkeletonCard />
            <SkeletonCard />
          </div>
        ) : (
          <>
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fill, minmax(320px, 1fr))",
                gap: "24px",
                marginBottom: 32,
              }}
            >
              {posts.map((post) => (
                <BlogCard key={post.id} post={post} />
              ))}
            </div>
            {totalPages > 1 && (
              <div
                className="mt-8 flex justify-center"
                style={{ display: "flex", justifyContent: "center", marginTop: 8 }}
              >
                <Pagination
                  current={page}
                  total={totalPages * limit}
                  pageSize={limit}
                  showSizeChanger={false}
                  showQuickJumper={true}
                  onChange={changePage}
                  itemRender={(current, type, original) => {
                    if (type === "page") return current;
                    if (type === "prev") return "Previous";
                    if (type === "next") return "Next";
                    return original;
                  }}
                />
              </div>
            )}
          </>
        )}
        <PageFooter />
      </div>
    </>
  );
}
