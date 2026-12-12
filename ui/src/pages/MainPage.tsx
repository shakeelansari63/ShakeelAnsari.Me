import { useEffect, useState } from "react";
import type { GitProfile } from "../models/types";
import { fetchUserProfile } from "../services/api";
import { seo } from "../data/seo";
import ToolBar from "../components/shared/ToolBar";
import Hero from "../components/Home/Hero";
import SkillsSection from "../components/Home/SkillsSection";
import WorkSection from "../components/Home/WorkSection";
import SectionTitle from "../components/Home/SectionTitle";
import AlsoSeeSection from "../components/Home/AlsoSeeSection";
import PageFooter from "../components/shared/PageFooter";
import SeoHead from "../components/shared/SeoHead";

export default function MainPage() {
  const [profile, setProfile] = useState<GitProfile | null>(null);

  useEffect(() => {
    fetchUserProfile().then(setProfile);
  }, []);

  const personJsonLd: Record<string, unknown> = {
    "@context": "https://schema.org",
    "@type": "Person",
    name: seo.name,
    url: `https://${seo.domain}/`,
    jobTitle: seo.title,
    sameAs: [
      seo.githubUrl,
      seo.linkedinUrl,
      seo.twitterUser ? `https://twitter.com/${seo.twitterUser}` : "",
    ].filter(Boolean),
  };

  return (
    <>
      <SeoHead
        title={`${seo.name} — ${seo.title}`}
        description={seo.description}
        jsonLd={personJsonLd}
      />
      <ToolBar />
      <div className="app-container">
        <Hero profile={profile} />

        <SectionTitle anchor="skills">Skills &amp; Expertise</SectionTitle>
        <SkillsSection />

        <SectionTitle anchor="experience">Work Experience</SectionTitle>
        <WorkSection />

        <SectionTitle anchor="see-also">Explore Further</SectionTitle>
        <AlsoSeeSection />

        <SectionTitle hideTitle />
        <PageFooter />
      </div>
    </>
  );
}
