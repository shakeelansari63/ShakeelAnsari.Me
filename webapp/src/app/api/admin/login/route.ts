import {
  adminConfigured,
  credentialsMatch,
  issueAdminToken,
} from "@/lib/auth";
import { clientIp } from "@/lib/client-ip";
import { apiError, json } from "@/lib/http";
import {
  incrementAttempts,
  isRateLimited,
  resetAttempts,
} from "@/lib/rate-limit";

export const dynamic = "force-dynamic";

interface LoginBody {
  username?: unknown;
  password?: unknown;
}

async function readBody(request: Request): Promise<LoginBody> {
  try {
    const contentType = request.headers.get("content-type") ?? "";
    if (contentType.includes("application/json")) {
      return (await request.json()) as LoginBody;
    }
    const form = await request.formData();
    return {
      username: form.get("username"),
      password: form.get("password"),
    };
  } catch {
    return {};
  }
}

/** `POST /api/admin/login` — 5 attempts per IP per 15 minutes. */
export async function POST(request: Request) {
  const ip = clientIp(request);

  if (isRateLimited(ip)) {
    return apiError("Too many attempts", 429);
  }

  const body = await readBody(request);
  const username = String(body.username ?? "").trim();
  const password = String(body.password ?? "");

  if (!adminConfigured()) {
    console.error("Admin credentials are not configured");
    return apiError("Server misconfigured", 500);
  }

  if (!credentialsMatch(username, password)) {
    incrementAttempts(ip);
    return apiError("Invalid credentials", 401);
  }

  resetAttempts(ip);

  const token = await issueAdminToken(username);
  if (!token) return apiError("Server misconfigured", 500);

  return json({ token });
}
