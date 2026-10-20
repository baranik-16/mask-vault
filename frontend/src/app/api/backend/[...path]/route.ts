
import type { NextRequest } from "next/server";

import {
  getBackendBearerToken,
  getServerApiBaseUrl,
} from "@/lib/config";

import {
  getCurrentUserId,
  createBackendIdentityAssertion,
} from "@/lib/auth";

type RouteContext = {
  params: Promise<{
    path: string[];
  }>;
};

const allowedProtectedRoots = new Set([
  "documents",
  "jobs",
]);

function buildBackendUrl(
  pathSegments: string[],
): string | null {
  if (
    pathSegments.length < 3 ||
    pathSegments[0] !== "api" ||
    pathSegments[1] !== "v1" ||
    !allowedProtectedRoots.has(
      pathSegments[2],
    )
  ) {
    return null;
  }

  const baseUrl =
    getServerApiBaseUrl().replace(
      /\/+$/,
      "",
    );

  const encodedPath =
    pathSegments
      .map(encodeURIComponent)
      .join("/");

  return `${baseUrl}/${encodedPath}`;
}

function buildRequestHeaders(
  request: NextRequest,
  userId: string,
): Headers {
  const headers = new Headers();

  const contentType =
    request.headers.get(
      "content-type",
    );

  const accept =
    request.headers.get(
      "accept",
    );

  const requestId =
    request.headers.get(
      "x-request-id",
    );

  const ifNoneMatch =
    request.headers.get(
      "if-none-match",
    );

  if (contentType) {
    headers.set(
      "Content-Type",
      contentType,
    );
  }

  if (accept) {
    headers.set(
      "Accept",
      accept,
    );
  }

  if (requestId) {
    headers.set(
      "X-Request-ID",
      requestId,
    );
  }

  if (ifNoneMatch) {
    headers.set(
      "If-None-Match",
      ifNoneMatch,
    );
  }

  const bearerToken =
    getBackendBearerToken();

  if (bearerToken) {
    headers.set(
      "Authorization",
      `Bearer ${bearerToken}`,
    );
  }

  headers.set("X-Mask-Vault-Identity", createBackendIdentityAssertion(userId));
  return headers;
}

function buildResponseHeaders(
  upstream: Response,
): Headers {
  const headers = new Headers();

  const forwardedHeaders = [
    "content-type",
    "content-disposition",
    "cache-control",
    "pragma",
    "etag",
    "x-content-type-options",
    "www-authenticate",
    "x-request-id",
  ];

  for (
    const headerName
    of forwardedHeaders
  ) {
    const value =
      upstream.headers.get(
        headerName,
      );

    if (value) {
      headers.set(
        headerName,
        value,
      );
    }
  }

  return headers;
}

async function proxyRequest(
  request: NextRequest,
  context: RouteContext,
): Promise<Response> {
  const userId = await getCurrentUserId();
  if (!userId) {
    return Response.json(
      {
        detail: "Authentication required.",
      },
      {
        status: 401,
      },
    );
  }

  const {
    path,
  } = await context.params;

  const backendUrl =
    buildBackendUrl(path);

  if (!backendUrl) {
    return Response.json(
      {
        detail:
          "Backend route is not available.",
      },
      {
        status: 404,
      },
    );
  }

  const method =
    request.method.toUpperCase();

  const hasBody =
    method !== "GET" &&
    method !== "HEAD";

  try {
    const body =
      hasBody
        ? await request.arrayBuffer()
        : undefined;

    const upstream =
      await fetch(
        backendUrl,
        {
          method,
          headers:
            buildRequestHeaders(
              request,
              userId,
            ),
          body,
          cache: "no-store",
        },
      );

    return new Response(
      upstream.body,
      {
        status:
          upstream.status,
        headers:
          buildResponseHeaders(
            upstream,
          ),
      },
    );
  } catch {
    return Response.json(
      {
        detail:
          "The document service is unavailable.",
      },
      {
        status: 502,
      },
    );
  }
}

export async function GET(
  request: NextRequest,
  context: RouteContext,
): Promise<Response> {
  return proxyRequest(
    request,
    context,
  );
}

export async function POST(
  request: NextRequest,
  context: RouteContext,
): Promise<Response> {
  return proxyRequest(
    request,
    context,
  );
}

export async function DELETE(
  request: NextRequest,
  context: RouteContext,
): Promise<Response> {
  return proxyRequest(
    request,
    context,
  );
}
