import { getLearnSubjects } from "@/lib/learn";
import { json } from "@/lib/http";

export const dynamic = "force-dynamic";

/** `GET /api/learn/subjects` — DB first, markdown fallback. */
export async function GET() {
  return json({ data: await getLearnSubjects() });
}
