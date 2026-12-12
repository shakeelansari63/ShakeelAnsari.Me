import { useState, useEffect } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { Button, Skeleton } from 'antd';
import { LeftOutlined } from '@ant-design/icons';
import ToolBar from '../components/shared/ToolBar';
import MarkdownRenderer from '../components/shared/MarkdownRenderer';
import PageFooter from '../components/shared/PageFooter';
import SeoHead from '../components/shared/SeoHead';
import ChapterNavigation from '../components/Learn/ChapterNavigation';
import { fetchChapterContent } from '../services/api';
import type { ChapterLink } from '../services/api';
import { seo } from '../data/seo';
import { buildSubjectTitle } from '../services/helper';

export default function ChapterReaderPage() {
  const { subjectId, chapterId } = useParams<{
    subjectId: string;
    chapterId: string;
  }>();
  const navigate = useNavigate();
  const [title, setTitle] = useState('');
  const [chapterTitle, setChapterTitle] = useState('');
  const [content, setContent] = useState('');
  const [prev, setPrev] = useState<ChapterLink | null>(null);
  const [next, setNext] = useState<ChapterLink | null>(null);
  const [loading, setLoading] = useState(true);
  const [notFound, setNotFound] = useState(false);
  const [jsonLd, setJsonLd] = useState<Record<string, unknown> | null>(null);

  useEffect(() => {
    if (subjectId && chapterId) {
      setLoading(true);
      setNotFound(false);
      setJsonLd(null);
      setTitle('');
      setChapterTitle('');
      fetchChapterContent(subjectId, chapterId)
        .then(data => {
          if (data) {
            const subjectTitle = buildSubjectTitle(subjectId);
            setChapterTitle(data.title);
            setTitle(`${data.title} — ${subjectTitle}`);
            setContent(data.content);
            setPrev(data.prev ?? null);
            setNext(data.next ?? null);
            setJsonLd(data.jsonLd ?? null);
          } else {
            setNotFound(true);
          }
        })
        .finally(() => setLoading(false));
    }
  }, [subjectId, chapterId]);

  const metaTitle = chapterTitle ? `${chapterTitle} — ${seo.name}` : `Learn — ${seo.name}`;

  return (
    <>
      <SeoHead
        title={metaTitle}
        description={chapterTitle ? `${chapterTitle} — ${seo.name}` : seo.description}
        type="article"
        jsonLd={jsonLd}
      />
      <ToolBar />
      <div className="app-container">
        <div className="mb-6">
          <Button
            type="text"
            icon={<LeftOutlined />}
            onClick={() => navigate(`/learn/${subjectId}`)}
            style={{ color: 'var(--ant-color-primary)' }}
          >
            Back to Subject
          </Button>
        </div>

        {loading ? (
          <div className="space-y-4">
            <Skeleton active avatar paragraph={{ rows: 3 }} />
          </div>
        ) : notFound ? (
          <div className="text-center py-12">
            <h2 style={{ color: 'var(--ant-color-text)' }}>Chapter not found</h2>
            <Button
              type="text"
              onClick={() => navigate(`/learn/${subjectId}`)}
              style={{ marginTop: 16, color: 'var(--ant-color-primary)' }}
            >
              Back to Subject
            </Button>
          </div>
        ) : (
          <article>
            <h1 className="text-2xl md:text-3xl font-bold mb-6" style={{ color: 'var(--ant-color-primary)' }}>
              {title}
            </h1>
            <MarkdownRenderer content={content} />
            <ChapterNavigation
              prev={prev}
              next={next}
              onNavigate={(id) => navigate(`/learn/${subjectId}/${id}`)}
            />
            <PageFooter style={{ marginTop: 8, paddingTop: 0 }} />
          </article>
        )}
      </div>
    </>
  );
}