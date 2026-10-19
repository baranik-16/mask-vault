import {
  createHmac,
  timingSafeEqual,
} from "node:crypto";

import { cookies } from "next/headers";

const SESSION_COOKIE =
  "mask_vault_session";

const SESSION_SECONDS =
  12 * 60 * 60;

function getRequiredEnvironment(
  name: string,
): string {
  const value =
    process.env[name]?.trim();

  if (!value) {
    throw new Error(
      `${name} is not configured.`,
    );
  }

  return value;
}

function sessionSecret(): string {
  return getRequiredEnvironment(
    "MASK_VAULT_SESSION_SECRET",
  );
}

function expectedUsername(): string {
  return getRequiredEnvironment(
    "MASK_VAULT_LOGIN_USERNAME",
  );
}

function expectedPassword(): string {
  return getRequiredEnvironment(
    "MASK_VAULT_LOGIN_PASSWORD",
  );
}

function safeEqual(
  supplied: string,
  expected: string,
): boolean {
  const left =
    Buffer.from(supplied, "utf8");

  const right =
    Buffer.from(expected, "utf8");

  if (left.length !== right.length) {
    return false;
  }

  return timingSafeEqual(
    left,
    right,
  );
}

function sign(
  payload: string,
): string {
  return createHmac(
    "sha256",
    sessionSecret(),
  )
    .update(payload)
    .digest("base64url");
}

export function validateCredentials(
  username: string,
  password: string,
): boolean {
  return (
    safeEqual(
      username,
      expectedUsername(),
    ) &&
    safeEqual(
      password,
      expectedPassword(),
    )
  );
}

export function createSessionToken(): string {
  const expiresAt =
    Math.floor(Date.now() / 1000) +
    SESSION_SECONDS;

  const payload =
    `${expectedUsername()}:${expiresAt}`;

  const encoded =
    Buffer.from(
      payload,
      "utf8",
    ).toString("base64url");

  return `${encoded}.${sign(encoded)}`;
}

export function verifySessionToken(
  token: string,
): boolean {
  const [
    encoded,
    suppliedSignature,
  ] = token.split(".");

  if (
    !encoded ||
    !suppliedSignature
  ) {
    return false;
  }

  const expectedSignature =
    sign(encoded);

  if (
    !safeEqual(
      suppliedSignature,
      expectedSignature,
    )
  ) {
    return false;
  }

  let decoded: string;

  try {
    decoded =
      Buffer.from(
        encoded,
        "base64url",
      ).toString("utf8");
  } catch {
    return false;
  }

  const separator =
    decoded.lastIndexOf(":");

  if (separator <= 0) {
    return false;
  }

  const username =
    decoded.slice(
      0,
      separator,
    );

  const expiresAt =
    Number(
      decoded.slice(
        separator + 1,
      ),
    );

  if (
    !Number.isFinite(
      expiresAt,
    )
  ) {
    return false;
  }

  return (
    username ===
      expectedUsername() &&
    expiresAt >
      Math.floor(
        Date.now() / 1000,
      )
  );
}

export async function hasValidSession(): Promise<boolean> {
  const cookieStore =
    await cookies();

  const token =
    cookieStore.get(
      SESSION_COOKIE,
    )?.value;

  if (!token) {
    return false;
  }

  try {
    return verifySessionToken(
      token,
    );
  } catch {
    return false;
  }
}

export async function setSessionCookie(): Promise<void> {
  const cookieStore =
    await cookies();

  cookieStore.set(
    SESSION_COOKIE,
    createSessionToken(),
    {
      httpOnly: true,
      secure:
        process.env.NODE_ENV ===
        "production",
      sameSite: "strict",
      path: "/",
      maxAge: SESSION_SECONDS,
    },
  );
}

export async function clearSessionCookie(): Promise<void> {
  const cookieStore =
    await cookies();

  cookieStore.set(
    SESSION_COOKIE,
    "",
    {
      httpOnly: true,
      secure:
        process.env.NODE_ENV ===
        "production",
      sameSite: "strict",
      path: "/",
      maxAge: 0,
    },
  );
}