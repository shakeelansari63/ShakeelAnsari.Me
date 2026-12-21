import { useState, useEffect, useMemo, useRef } from 'react';
import type { InputRef } from 'antd';
import { useParams, useNavigate } from 'react-router-dom';
import { Card, Button, Skeleton, Row, Col, Typography, Input } from 'antd';
import { LeftOutlined, ArrowRightOutlined, SearchOutlined } from '@ant-design/icons';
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
  const [searchQuery, setSearchQuery] = useState('');
  const [loading, setLoading] = useState(true);
  const searchInputRef = useRef<InputRef>(null);

  useEffect(() => {
    if (subjectId) {
      setLoading(true);
      setSearchQuery('');
      searchInputRef.current?.focus();
      fetchSubjectChapters(subjectId)
        .then(setChapters)
        .finally(() => setLoading(false));
    }
  }, [subjectId]);

  const subjectTitle = subjectId ? buildSubjectTitle(subjectId) : '';

  const filteredChapters = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();
    if (!query) return chapters;
    return chapters.filter(chapter => chapter.title.toLowerCase().includes(query));
  }, [chapters, searchQuery]);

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

        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-6">
          <h1 className="text-2xl font-bold" style={{ color: 'var(--ant-color-text)' }}>{subjectTitle}</h1>
          <Input
            ref={searchInputRef}
            autoFocus
            allowClear
            prefix={<SearchOutlined />}
            placeholder="Search chapters..."
            aria-label="Search chapters"
            value={searchQuery}
            onChange={e => setSearchQuery(e.target.value)}
            disabled={!loading && chapters.length === 0}
            style={{ width: '100%', maxWidth: 260 }}
          />
        </div>

        {loading ? (
          <Row gutter={[32, 32]}>
            {[0, 1, 2, 3, 4, 5].map(i => (
              <Col key={i} xs={24} sm={12} lg={8}>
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
        ) : filteredChapters.length === 0 ? (
          <div className="text-center py-12">
            <div style={{ fontSize: '3rem', color: 'var(--ant-color-text-tertiary)', marginBottom: 16 }}>
              🔍
            </div>
            <Typography.Title level={4} style={{ color: 'var(--ant-color-text-secondary)' }}>
              No chapters match “{searchQuery.trim()}”.
            </Typography.Title>
          </div>
        ) : (
          <Row gutter={[32, 32]}>
            {filteredChapters.map(chapter => {
              const chapterNumber = getChapterNumber(chapter.chapter_id);
              return (
                <Col key={chapter.id} xs={24} sm={12} lg={8}>
                  <Card
                    className="glow-card group"
                    style={{
                      cursor: 'pointer',
                      borderRadius: 12,
                      height: '100%',
                      display: 'flex',
                      flexDirection: 'column',
                    }}
                    styles={{ body: { flex: 1, display: 'flex', alignItems: 'flex-start', padding: 24 } }}
                    onClick={() => navigate(`/learn/${subjectId}/${chapter.chapter_id}`)}
                  >
                    <div className="flex items-start gap-4 w-full">
                      <span
                        aria-label={chapterNumber ? `Topic ${chapterNumber}` : undefined}
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          flexShrink: 0,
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
                      <div
                        className="line-clamp-4 font-semibold flex-1 px-1"
                        style={{ fontSize: '1.25rem', lineHeight: 1.35, color: 'var(--ant-color-text)' }}
                      >
                        {chapter.title}
                      </div>
                      <ArrowRightOutlined
                        aria-hidden="true"
                        className="shrink-0 self-center transition-all duration-200 group-hover:translate-x-1"
                        style={{ color: 'var(--ant-color-text-tertiary)', fontSize: '0.95rem' }}
                      />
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
