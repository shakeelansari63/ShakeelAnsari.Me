import { userData } from "../data/profile";
import type {
  BlogPost,
  LearnSubject,
  LearnChapter,
  AnalyticsData,
  JsonLd,
} from "../models/types";
import type {
  GitProfile,
  GitProject,
  ContribSubject,
  ContributionData,
  ContributionResult,
} from "../models/types";

const baseApiUrl = "https://api.github.com";

export async function fetchUserProfile(): Promise<GitProfile | null> {
  try {
    const res = await fetch(`${baseApiUrl}/users/${userData.githubUser}`);
    if (!res.ok) return null;
    return res.json();
  } catch {
    return null;
  }
}

export async function fetchUserProjects(): Promise<GitProject[]> {
  try {
    const res = await fetch(
      `${baseApiUrl}/search/repositories?q=user:${userData.githubUser}+fork:false+archived:false&sort=updated&order=desc&per_page=6&type=Repositories`,
    );
    if (!res.ok) return [];
    const data = await res.json();
    return data.items ?? [];
  } catch {
    return [];
  }
}

export interface BlogPostsResponse {
  data: BlogPost[];
  page: number;
  limit: number;
  total: number;
  totalPages: number;
}

export async function fetchBlogPosts(
  page = 1,
  limit = 5,
): Promise<BlogPostsResponse> {
  try {
    const res = await fetch(`/api/blogs?page=${page}&limit=${limit}`);
    if (!res.ok) {
      return { data: [], page: 1, limit, total: 0, totalPages: 1 };
    }
    return res.json();
  } catch {
    return { data: [], page: 1, limit, total: 0, totalPages: 1 };
  }
}

export async function fetchRelatedBlogPosts(
  id: string,
): Promise<BlogPost[]> {
  try {
    const res = await fetch(`/api/blogs/${id}/related`);
    if (!res.ok) return [];
    const data = await res.json();
    return data.data ?? [];
  } catch {
    return [];
  }
}

export async function fetchBlogContent(id: string): Promise<string | null> {
  try {
    const res = await fetch(`/api/blogs/${id}/content`);
    if (!res.ok) return null;
    const data = await res.json();
    return data.content ?? null;
  } catch {
    return null;
  }
}

export async function fetchBlogPost(id: string): Promise<BlogPost | null> {
  try {
    const res = await fetch(`/api/blogs/${id}`);
    if (!res.ok) return null;
    return res.json();
  } catch {
    return null;
  }
}

export interface BlogStats {
  views: number;
  likes: number;
  liked?: boolean;
}

export async function fetchBlogStats(id: string): Promise<BlogStats> {
  try {
    const res = await fetch(`/api/blogs/${id}/stats`);
    if (!res.ok) return { views: 0, likes: 0 };
    return res.json();
  } catch {
    return { views: 0, likes: 0 };
  }
}

export async function recordBlogView(
  id: string,
): Promise<{ views: number } | null> {
  try {
    const res = await fetch(`/api/blogs/${id}/view`, { method: "POST" });
    if (!res.ok) return null;
    return res.json();
  } catch {
    return null;
  }
}

export async function likeBlog(
  id: string,
): Promise<{ likes: number; liked: boolean } | null> {
  try {
    const res = await fetch(`/api/blogs/${id}/like`, { method: "POST" });
    if (!res.ok) return null;
    return res.json();
  } catch {
    return null;
  }
}

export async function fetchLearnSubjects(): Promise<LearnSubject[]> {
  try {
    const res = await fetch("/api/learn/subjects");
    if (!res.ok) return [];
    const data = await res.json();
    return data.data ?? [];
  } catch {
    return [];
  }
}

export async function fetchSubjectChapters(
  subjectId: string,
): Promise<LearnChapter[]> {
  try {
    const res = await fetch(`/api/learn/subjects/${subjectId}/chapters`);
    if (!res.ok) return [];
    const data = await res.json();
    return data.data ?? [];
  } catch {
    return [];
  }
}

export interface ChapterLink {
  chapter_id: string;
  title: string;
}

export interface ChapterContent {
  title: string;
  content: string;
  prev: ChapterLink | null;
  next: ChapterLink | null;
  jsonLd?: JsonLd;
}

export async function fetchChapterContent(
  subjectId: string,
  chapterId: string,
): Promise<ChapterContent | null> {
  try {
    const res = await fetch(
      `/api/learn/subjects/${subjectId}/chapters/${chapterId}/content`,
    );
    if (!res.ok) return null;
    return res.json();
  } catch {
    return null;
  }
}

export interface ProductContent {
  title: string;
  excerpt: string;
  image: string;
  tags: string[];
  content: string;
  jsonLd?: JsonLd;
}

export async function fetchProductContent(
  id: string,
): Promise<ProductContent | null> {
  try {
    const res = await fetch(`/api/products/${id}/content`);
    if (!res.ok) return null;
    return res.json();
  } catch {
    return null;
  }
}

export async function fetchAnalytics(
  token: string,
  blogId?: string,
): Promise<AnalyticsData | null> {
  try {
    const body: Record<string, string> = {};
    if (blogId) body.blog_id = blogId;
    const res = await fetch("/api/admin/analytics", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify(body),
    });
    if (!res.ok) return null;
    return res.json();
  } catch {
    return null;
  }
}

let contributionResultPromise: Promise<ContributionResult | null> | null = null;

function getContributionResult(): Promise<ContributionResult | null> {
  if (!contributionResultPromise) {
    contributionResultPromise = (async () => {
      try {
        const res = await fetch(
          `/api/github/contributions?user=${userData.githubUser}`,
        );
        if (!res.ok) return null;
        return (await res.json()) as ContributionResult;
      } catch {
        return null;
      }
    })();
    contributionResultPromise.then((result) => {
      if (result === null) contributionResultPromise = null;
    });
  }
  return contributionResultPromise;
}

export function fetchContributionCounts(): Promise<ContributionData[] | null> {
  return getContributionResult().then((result) =>
    result ? result.contributions.flat() : null,
  );
}

export async function fetchUserContributions(): Promise<ContribSubject | null> {
  const contribResult = await getContributionResult();
  if (!contribResult) return null;

  let contribData: ContributionData[] = [];
  contribResult.contributions.forEach(
    (contrib) => (contribData = [...contribData, ...contrib]),
  );

  const hmData = contribData.map((contrib) => ({
    date: new Date(contrib.date),
    value: parseInt(contrib.intensity),
  }));

  const startDate = hmData.reduce((a, b) => (a.date < b.date ? a : b)).date;
  const endDate = hmData.reduce((a, b) => (a.date > b.date ? a : b)).date;

  return { data: hmData, startDate, endDate };
}
