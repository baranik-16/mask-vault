"use client";

import {
  useRouter,
} from "next/navigation";

import {
  useState,
} from "react";

export function LogoutButton() {
  const router =
    useRouter();

  const [
    loading,
    setLoading,
  ] = useState(false);

  async function logout(): Promise<void> {
    setLoading(true);

    try {
      await fetch(
        "/api/auth/logout",
        {
          method: "POST",
        },
      );
    } finally {
      router.replace("/login");
      router.refresh();
    }
  }

  return (
    <button
      className="logoutButton"
      type="button"
      onClick={logout}
      disabled={loading}
    >
      {loading
        ? "Signing out..."
        : "Sign out"}
    </button>
  );
}