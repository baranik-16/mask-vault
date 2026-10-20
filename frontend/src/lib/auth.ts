import { createHmac, timingSafeEqual } from "node:crypto";
import { cookies } from "next/headers";

const SESSION_COOKIE = "mask_vault_session";
const SESSION_SECONDS = 12 * 60 * 60;
export const LEGACY_ADMIN_ID = "00000000-0000-4000-8000-000000000001";
const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;

function getRequiredEnvironment(name: string): string {
  const value = process.env[name]?.trim();
  if (!value) throw new Error(`${name} is not configured.`);
  return value;
}

function safeEqual(supplied: string, expected: string): boolean {
  const left = Buffer.from(supplied, "utf8");
  const right = Buffer.from(expected, "utf8");
  return left.length === right.length && timingSafeEqual(left, right);
}

function sign(payload: string): string {
  return createHmac("sha256", getRequiredEnvironment("MASK_VAULT_SESSION_SECRET"))
    .update(`mask-vault-session-v2:${payload}`)
    .digest("base64url");
}

export function validateCredentials(username: string, password: string): boolean {
  const configured = getRequiredEnvironment("MASK_VAULT_LOGIN_USERNAME");
  const configuredPassword = getRequiredEnvironment("MASK_VAULT_LOGIN_PASSWORD");
  return safeEqual(username, configured) && safeEqual(password, configuredPassword);
}

export function isReservedUsername(username: string): boolean {
  const configured = getRequiredEnvironment("MASK_VAULT_LOGIN_USERNAME");
  return username.trim().toLowerCase() === configured.toLowerCase();
}

export function createSessionToken(userId: string): string {
  if (!UUID_PATTERN.test(userId)) throw new Error("Invalid authenticated user.");
  const payload = JSON.stringify({ v: 2, uid: userId, exp: Math.floor(Date.now() / 1000) + SESSION_SECONDS });
  const encoded = Buffer.from(payload, "utf8").toString("base64url");
  return `${encoded}.${sign(encoded)}`;
}

export function verifySessionToken(token: string): string | null {
  const parts = token.split(".");
  if (parts.length !== 2 || !parts[0] || !parts[1]) return null;
  try {
    const encoded = parts[0];
    if (!safeEqual(parts[1], sign(encoded))) return null;
    const payload = JSON.parse(Buffer.from(encoded, "base64url").toString("utf8")) as {
      v?: number; uid?: string; exp?: number;
    };
    if (payload.v !== 2 || typeof payload.uid !== "string" ||
        !UUID_PATTERN.test(payload.uid) || typeof payload.exp !== "number" ||
        !Number.isInteger(payload.exp) || payload.exp <= Math.floor(Date.now() / 1000) ||
        payload.exp > Math.floor(Date.now() / 1000) + SESSION_SECONDS) {
      return null;
    }
    return payload.uid;
  } catch {
    return null;
  }
}

export async function getCurrentUserId(): Promise<string | null> {
  const cookieStore = await cookies();
  const token = cookieStore.get(SESSION_COOKIE)?.value;
  return token ? verifySessionToken(token) : null;
}

export async function hasValidSession(): Promise<boolean> {
  return (await getCurrentUserId()) !== null;
}

export async function setSessionCookie(userId: string): Promise<void> {
  const cookieStore = await cookies();
  cookieStore.set(SESSION_COOKIE, createSessionToken(userId), {
    httpOnly: true,
    secure: process.env.NODE_ENV === "production",
    sameSite: "strict",
    path: "/",
    maxAge: SESSION_SECONDS,
  });
}

export async function clearSessionCookie(): Promise<void> {
  const cookieStore = await cookies();
  cookieStore.set(SESSION_COOKIE, "", {
    httpOnly: true,
    secure: process.env.NODE_ENV === "production",
    sameSite: "strict",
    path: "/",
    maxAge: 0,
  });
}

export function createBackendIdentityAssertion(userId: string): string {
  if (!UUID_PATTERN.test(userId)) throw new Error("Invalid authenticated user.");
  const expires = Math.floor(Date.now() / 1000) + 90;
  const payload = `${userId}:${expires}`;
  const secret = getRequiredEnvironment("MASK_VAULT_IDENTITY_SIGNING_SECRET");
  const signature = createHmac("sha256", secret)
    .update(`mask-vault-identity-v1:${payload}`)
    .digest("hex");
  return `${payload}:${signature}`;
}
