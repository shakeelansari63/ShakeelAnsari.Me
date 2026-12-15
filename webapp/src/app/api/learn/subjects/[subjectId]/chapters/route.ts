import path from "node:path";
import { getSubjectChapters } from "@/lib/learn";
import { validateId } from "@/lib/content";
import { apiError, json } from "@/lib/http";

export const dynamic = "force-dynamic";

interface RouteProps {
  params: Promise<{ subjectId: string }>;
}

/** `GET /api/learn/subjects/{subjectId}/chapters` */
export async function GET(_request: Request, { params }: RouteProps) {
  const subjectId = path.basename((await params).subjectId);
  if (!validateId(subjectId)) {
    return apiError("Invalid subject ID", 400);
  }

  return json({ data: await getSubjectChapters(subjectId) });
}
