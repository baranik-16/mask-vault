import {
  setSessionCookie,
  validateCredentials,
} from "@/lib/auth";

type LoginBody = {
  username?: string;
  password?: string;
};

export async function POST(
  request: Request,
): Promise<Response> {
  let body: LoginBody;

  try {
    body =
      (await request.json()) as LoginBody;
  } catch {
    return Response.json(
      {
        detail:
          "Invalid login request.",
      },
      {
        status: 400,
      },
    );
  }

  const username =
    body.username ?? "";

  const password =
    body.password ?? "";

  let valid = false;

  try {
    valid =
      validateCredentials(
        username,
        password,
      );
  } catch {
    return Response.json(
      {
        detail:
          "Login is not configured.",
      },
      {
        status: 503,
      },
    );
  }

  if (!valid) {
    return Response.json(
      {
        detail:
          "Invalid username or password.",
      },
      {
        status: 401,
      },
    );
  }

  await setSessionCookie();

  return Response.json({
    authenticated: true,
  });
}