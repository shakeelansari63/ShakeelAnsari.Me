import { useEffect, useState } from 'react';
import type { GitProject } from '../models/types';
import { fetchUserProjects } from '../services/api';
import { seo } from '../data/seo';
import ToolBar from '../components/shared/ToolBar';
import SectionTitle from '../components/Home/SectionTitle';
import StatsSection from '../components/Home/StatsSection';
import ProjectsSection from '../components/Home/ProjectsSection';
import LanguagesSection from '../components/Home/LanguagesSection';
import StreakSection from '../components/Home/StreakSection';
import ActivitySection from '../components/Home/ActivitySection';
import PageFooter from '../components/shared/PageFooter';
import SeoHead from '../components/shared/SeoHead';

export default function StatsPage() {
  const [projects, setProjects] = useState<GitProject[]>([]);

  useEffect(() => {
    fetchUserProjects().then(setProjects);
  }, []);

  return (
    <>
      <SeoHead
        title={`Stats — ${seo.name}`}
        description={`GitHub Stats of ${seo.name}`}
        robots="noindex, follow"
      />
      <ToolBar />
      <div className="app-container">
        <h1 className="text-3xl font-bold mb-6" style={{ color: 'var(--ant-color-text)' }}>GitHub Stats</h1>
        <div id="stats" className="mb-6 h-5" />
        <StatsSection />

        <SectionTitle anchor="languages">GitHub Languages</SectionTitle>
        <LanguagesSection />

        <SectionTitle anchor="contributions">Streaks & Productivity</SectionTitle>
        <StreakSection />

        <SectionTitle anchor="activity">Activity Graph</SectionTitle>
        <ActivitySection />

        <SectionTitle anchor="projects">GitHub Projects</SectionTitle>
        <ProjectsSection projects={projects} />

        <SectionTitle hideTitle />
        <PageFooter />
      </div>
    </>
  );
}
