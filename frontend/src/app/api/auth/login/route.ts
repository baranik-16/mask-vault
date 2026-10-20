import { AccountApiError, requestAccount } from "@/lib/account-api";
import { LEGACY_ADMIN_ID, setSessionCookie, validateCredentials } from "@/lib/auth";

type LoginBody = { username?: unknown; password?: unknown };

export async function POST(request: Request): Promise<Response> {
  if (Number(request.headers.get("content-length") ?? 0) > 8192) {
    return Response.json({ detail: "Invalid login request." }, { status: 413 });
  }
  let body: LoginBody;
  try { body = (await request.json()) as LoginBody; }
  catch { return Response.json({ detail: "Invalid login request." }, { status: 400 }); }
  if (typeof body.username !== "string" || typeof body.password !== "string" ||
      body.username.length > 80 || body.password.length > 300) {
    return Response.json({ detail: "Invalid login request." }, { status: 400 });
  }
  try {
    if (validateCredentials(body.username, body.password)) {
      await setSessionCookie(LEGACY_ADMIN_ID);
      return Response.json({ authenticated: true }, { headers: { "Cache-Control": "no-store" } });
    }
    const user = await requestAccount("login", body.username, body.password);
    await setSessionCookie(user.id);
    return Response.json({ authenticated: true }, { headers: { "Cache-Control": "no-store" } });
  } catch (error) {
    if (error instanceof AccountApiError && error.status !== 401) {
      return Response.json({ detail: error.message }, { status: error.status });
    }
    return Response.json({ detail: "Invalid username or password." }, { status: 401 });
  }
}
