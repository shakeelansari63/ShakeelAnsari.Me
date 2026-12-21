import { useState, useEffect } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { Card, Button, Skeleton, Row, Col, Typography } from 'antd';
import { LeftOutlined, ArrowRightOutlined } from '@ant-design/icons';
import ToolBar from '../components/shared/ToolBar';
import PageFooter from '../components/shared/PageFooter';
import SeoHead from '../components/shared/SeoHead';
import { fetchSubjectChapters } from '../services/api';
import type { LearnChapter } from '../models/types';
import { seo } from '../data/seo';
import { settings } from '../data/settings';
import { buildSubjectTitle } from '../services/helper';

export default function SubjectPage() {
  const { subjectId } = useParams<{ subjectId: string }>();
  const navigate = useNavigate();
  const [chapters, setChapters] = useState<LearnChapter[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (subjectId) {
      fetchSubjectChapters(subjectId)
        .then(setChapters)
        .finally(() => setLoading(false));
    }
  }, [subjectId]);

  const subjectTitle = subjectId ? buildSubjectTitle(subjectId) : '';

  const getChapterNumber = (chapterId: string): string | null => {
    const match = chapterId.match(/^ch(\d+)/i) ?? chapterId.match(/(\d+)/);
    return match ? String(parseInt(match[1], 10)).padStart(2, '0') : null;
  };

  return (
    <>
      <SeoHead
        title={subjectTitle ? `${subjectTitle} — Learn — ${seo.name}` : `Learn — ${seo.name}`}
        description={`${subjectTitle} — learning resources by ${seo.name}.`}
        type="article"
      />
      <ToolBar />
      <div className="app-container">
        <div className="mb-6">
          <Button
            type="text"
            icon={<LeftOutlined />}
            onClick={() => navigate('/learn')}
            style={{ color: 'var(--ant-color-primary)' }}
          >
            Back to Learn
          </Button>
        </div>

        <h1 className="text-2xl font-bold mb-6" style={{ color: 'var(--ant-color-text)' }}>{subjectTitle}</h1>

        {loading ? (
          <Row gutter={[24, 24]}>
            {[0, 1, 2, 3, 4, 5].map(i => (
              <Col key={i} xs={24} sm={12} lg={8} xl={6}>
                <Card style={{ borderRadius: 12 }}>
                  <Skeleton
                    active
                    avatar={{ shape: 'square', size: 44 }}
                    title={{ width: '65%' }}
                    paragraph={{ rows: 1, width: '45%' }}
                  />
                </Card>
              </Col>
            ))}
          </Row>
        ) : chapters.length === 0 ? (
          <div className="text-center py-12">
            <div style={{ fontSize: '3rem', color: 'var(--ant-color-text-tertiary)', marginBottom: 16 }}>
              📖
            </div>
            <Typography.Title level={4} style={{ color: 'var(--ant-color-text-secondary)' }}>
              No chapters yet.
            </Typography.Title>
          </div>
        ) : (
          <Row gutter={[24, 24]}>
            {chapters.map(chapter => {
              const chapterNumber = getChapterNumber(chapter.chapter_id);
              return (
                <Col key={chapter.id} xs={24} sm={12} lg={8} xl={6}>
                  <Card
                    className="glow-card group"
                    style={{
                      cursor: 'pointer',
                      borderRadius: 12,
                      height: '100%',
                      display: 'flex',
                      flexDirection: 'column',
                    }}
                    styles={{ body: { flex: 1, display: 'flex', flexDirection: 'column', gap: 16, padding: 20 } }}
                    onClick={() => navigate(`/learn/${subjectId}/${chapter.chapter_id}`)}
                  >
                    <div className="flex items-center justify-between gap-3">
                      <span
                        aria-label={chapterNumber ? `Topic ${chapterNumber}` : undefined}
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          minWidth: 44,
                          height: 44,
                          padding: '0 8px',
                          borderRadius: 12,
                          background: `linear-gradient(135deg, ${settings.themeColor} 0%, #743ad5 100%)`,
                          color: '#fff',
                          fontSize: '1rem',
                          fontWeight: 700,
                          lineHeight: 1,
                          letterSpacing: '0.02em',
                        }}
                      >
                        {chapterNumber ?? '—'}
                      </span>
                      <ArrowRightOutlined
                        aria-hidden="true"
                        className="transition-all duration-200 group-hover:translate-x-1"
                        style={{ color: 'var(--ant-color-text-tertiary)', fontSize: '0.95rem' }}
                      />
                    </div>
                    <div
                      className="line-clamp-2 font-semibold"
                      style={{ fontSize: '1rem', lineHeight: 1.45, color: 'var(--ant-color-text)' }}
                    >
                      {chapter.title}
                    </div>
                  </Card>
                </Col>
              );
            })}
          </Row>
        )}
        <PageFooter />
      </div>
    </>
  );
}
