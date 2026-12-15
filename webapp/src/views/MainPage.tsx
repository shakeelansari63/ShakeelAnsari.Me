"use client";

import { useEffect, useState } from "react";
import type { GitProfile } from "../models/types";
import { fetchUserProfile } from "../services/api";
import ToolBar from "../components/shared/ToolBar";
import Hero from "../components/Home/Hero";
import SkillsSection from "../components/Home/SkillsSection";
import WorkSection from "../components/Home/WorkSection";
import SectionTitle from "../components/Home/SectionTitle";
import AlsoSeeSection from "../components/Home/AlsoSeeSection";
import PageFooter from "../components/shared/PageFooter";

export default function MainPage() {
  const [profile, setProfile] = useState<GitProfile | null>(null);

  useEffect(() => {
    fetchUserProfile().then(setProfile);
  }, []);

  return (
    <>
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
