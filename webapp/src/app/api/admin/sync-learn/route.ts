import { verifyAdmin } from "@/lib/auth";
import { getDb } from "@/lib/db";
import { apiError, json } from "@/lib/http";
import { syncLearn } from "@/lib/sync";

export const dynamic = "force-dynamic";

/** `POST /api/admin/sync-learn` */
export async function POST(request: Request) {
  if (!getDb()) return apiError("Database not available", 503);
  if (!(await verifyAdmin(request))) return apiError("Unauthorized", 401);

  try {
    const result = await syncLearn();
    if (!result) return apiError("Database not available", 503);
    return json({
      message: `Synced ${result.subjects} subjects and ${result.chapters} chapters`,
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Sync failed";
    console.error("Learn sync failed:", error);
    return apiError(message, 500);
  }
}
