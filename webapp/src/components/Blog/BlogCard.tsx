"use client";

import { useRouter } from 'next/navigation';
import { Card, Tag, Space } from 'antd';
import { EyeOutlined, HeartOutlined } from '@ant-design/icons';
import type { BlogPost } from '../../models/types';
import { settings } from '../../data/settings';

interface Props {
  post: BlogPost;
}

const tagStyle = {
  backgroundColor: `${settings.themeColor}1a`,
  borderColor: `${settings.themeColor}4d`,
  color: settings.themeColor,
  fontSize: '0.75rem',
};

export default function BlogCard({ post }: Props) {
  const router = useRouter();

  return (
    <div style={{ height: '100%', minWidth: 0 }}>
      <Card
        className="glow-card"
        cover={
          post.bannerImage ? (
            <img
              src={
                post.bannerImage.startsWith('/') || post.bannerImage.startsWith('http')
                  ? post.bannerImage
                  : `/api/blogs/images/${post.bannerImage}`
              }
              alt={post.title}
              style={{
                width: '100%',
                aspectRatio: '16/9',
                objectFit: 'cover',
                borderRadius: '8px 8px 0 0',
              }}
              loading="lazy"
            />
          ) : null
        }
        actions={[
          <Space key="stats" size="small" style={{ color: 'var(--ant-color-text-tertiary)' }}>
            <span>
              <EyeOutlined style={{ marginRight: 4 }} />
              {post.views}
            </span>
            <span>
              <HeartOutlined style={{ marginRight: 4 }} />
              {post.likes}
            </span>
          </Space>,
        ]}
        onClick={() => router.push(`/blog/${post.id}`)}
        style={{
          cursor: 'pointer',
          borderRadius: 12,
          transition: 'box-shadow 0.3s',
          height: '100%',
          display: 'flex',
          flexDirection: 'column',
        }}
        styles={{
          body: { flex: 1, display: 'flex', flexDirection: 'column', width: '100%' },
        }}
      >
        <Card.Meta
          title={<h3 style={{ margin: 0, fontSize: '1.125rem', fontWeight: 600, whiteSpace: 'normal', overflow: 'visible', textOverflow: 'clip', lineHeight: 1.4, wordBreak: 'break-word' }}>{post.title}</h3>}
          description={
            <div className="flex flex-col gap-2" style={{ flex: 1, display: 'flex', flexDirection: 'column', height: '100%' }}>
              <span className="text-sm" style={{ color: 'var(--ant-color-text-tertiary)' }}>
                {post.date} · {post.readTime}
              </span>
              <p
                className="m-0"
                style={{
                  color: 'var(--ant-color-text-secondary)',
                  fontFamily: "var(--font-space-grotesk), sans-serif",
                  fontSize: '0.9375rem',
                }}
              >
                {post.excerpt}
              </p>
              <div style={{ flex: 1 }} />
              <Space wrap size={[8, 4]}>
                {post.tags.map(tag => (
                  <Tag key={tag} style={tagStyle}>
                    {tag}
                  </Tag>
                ))}
              </Space>
            </div>
          }
        />
      </Card>
    </div>
  );
}