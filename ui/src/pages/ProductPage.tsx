import { useState, useEffect } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { Button, Skeleton } from 'antd';
import { LeftOutlined } from '@ant-design/icons';
import ToolBar from '../components/shared/ToolBar';
import MarkdownRenderer from '../components/shared/MarkdownRenderer';
import PageFooter from '../components/shared/PageFooter';
import SeoHead from '../components/shared/SeoHead';
import { fetchProductContent } from '../services/api';
import { seo } from '../data/seo';

export default function ProductPage() {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const [title, setTitle] = useState('');
  const [excerpt, setExcerpt] = useState('');
  const [image, setImage] = useState('');
  const [tags, setTags] = useState<string[]>([]);
  const [content, setContent] = useState('');
  const [loading, setLoading] = useState(true);
  const [notFound, setNotFound] = useState(false);
  const [jsonLd, setJsonLd] = useState<Record<string, unknown> | null>(null);

  useEffect(() => {
    if (id) {
      setJsonLd(null);
      setLoading(true);
      setNotFound(false);
      fetchProductContent(id).then(data => {
        if (data) {
          setTitle(data.title);
          setExcerpt(data.excerpt);
          setImage(data.image);
          setTags(data.tags ?? []);
          setContent(data.content);
          setJsonLd(data.jsonLd ?? null);
        } else {
          setNotFound(true);
        }
        setLoading(false);
      });
    }
  }, [id]);

  const metaTitle = title ? `${title} — ${seo.name}` : `Product — ${seo.name}`;
  const metaDesc = excerpt || seo.description;

  return (
    <>
      <SeoHead
        title={metaTitle}
        description={metaDesc}
        type="product"
        image={image}
        keywords={tags.length > 0 ? tags.join(', ') : undefined}
        jsonLd={jsonLd}
      />
      <ToolBar />
      <div className="app-container">
        <div className="mb-6">
          <Button
            type="text"
            icon={<LeftOutlined />}
            onClick={() => navigate('/expo')}
            style={{ color: 'var(--ant-color-primary)' }}
          >
            Back to Expo
          </Button>
        </div>

        {loading ? (
          <div className="space-y-4">
            <Skeleton active avatar paragraph={{ rows: 3 }} />
          </div>
        ) : notFound ? (
          <div className="text-center py-12">
            <h2 style={{ color: 'var(--ant-color-text)' }}>Product not found</h2>
            <Button
              type="text"
              onClick={() => navigate('/expo')}
              style={{ marginTop: 16, color: 'var(--ant-color-primary)' }}
            >
              Back to Expo
            </Button>
          </div>
        ) : (
          <article>
            <h1 className="text-2xl md:text-3xl font-bold mb-6" style={{ color: 'var(--ant-color-primary)' }}>
              {title}
            </h1>
            <MarkdownRenderer content={content} />
            <PageFooter />
          </article>
        )}
      </div>
    </>
  );
}