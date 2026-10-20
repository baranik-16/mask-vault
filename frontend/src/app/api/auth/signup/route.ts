import { AccountApiError, requestAccount } from "@/lib/account-api";
import { isReservedUsername } from "@/lib/auth";

type SignupBody = { username?: unknown; password?: unknown };

export async function POST(request: Request): Promise<Response> {
  if (Number(request.headers.get("content-length") ?? 0) > 8192) {
    return Response.json({ detail: "Invalid signup request." }, { status: 413 });
  }
  let body: SignupBody;
  try { body = (await request.json()) as SignupBody; }
  catch { return Response.json({ detail: "Invalid signup request." }, { status: 400 }); }
  if (typeof body.username !== "string" || typeof body.password !== "string" ||
      body.username.length > 80 || body.password.length > 300) {
    return Response.json({ detail: "Invalid signup request." }, { status: 400 });
  }
  try {
    if (isReservedUsername(body.username)) {
      return Response.json({ detail: "This username is unavailable." }, { status: 409 });
    }
    await requestAccount("signup", body.username, body.password);
    return Response.json({ created: true }, { status: 201, headers: { "Cache-Control": "no-store" } });
  } catch (error) {
    if (error instanceof AccountApiError) {
      return Response.json({ detail: error.message }, { status: error.status });
    }
    return Response.json({ detail: "Account registration is unavailable." }, { status: 503 });
  }
}
