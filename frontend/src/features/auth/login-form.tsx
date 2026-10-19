"use client";

import {
  FormEvent,
  useState,
} from "react";

import {
  useRouter,
} from "next/navigation";

export function LoginForm() {
  const router =
    useRouter();

  const [
    username,
    setUsername,
  ] = useState("");

  const [
    password,
    setPassword,
  ] = useState("");

  const [
    error,
    setError,
  ] = useState<string | null>(
    null,
  );

  const [
    loading,
    setLoading,
  ] = useState(false);

  async function submit(
    event: FormEvent<HTMLFormElement>,
  ): Promise<void> {
    event.preventDefault();

    setLoading(true);
    setError(null);

    try {
      const response =
        await fetch(
          "/api/auth/login",
          {
            method: "POST",
            headers: {
              "Content-Type":
                "application/json",
            },
            body: JSON.stringify({
              username,
              password,
            }),
          },
        );

      if (!response.ok) {
        const payload =
          (await response.json()) as {
            detail?: string;
          };

        throw new Error(
          payload.detail ??
            "Login failed.",
        );
      }

      router.replace("/");
      router.refresh();
    } catch (caughtError) {
      setError(
        caughtError instanceof Error
          ? caughtError.message
          : "Login failed.",
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <form
      className="loginCard"
      onSubmit={submit}
    >
      <div>
        <p className="eyebrow">
          Secure document workspace
        </p>

        <h1 className="loginTitle">
          Mask-Vault
        </h1>

        <p className="loginCopy">
          Sign in to access the private
          document processing workspace.
        </p>
      </div>

      <label className="loginField">
        Username
        <input
          value={username}
          autoComplete="username"
          onChange={(event) =>
            setUsername(
              event.target.value,
            )
          }
          required
        />
      </label>

      <label className="loginField">
        Password
        <input
          type="password"
          value={password}
          autoComplete="current-password"
          onChange={(event) =>
            setPassword(
              event.target.value,
            )
          }
          required
        />
      </label>

      {error ? (
        <p className="formError">
          {error}
        </p>
      ) : null}

      <button
        className="primaryButton"
        type="submit"
        disabled={loading}
      >
        {loading
          ? "Signing in..."
          : "Sign in"}
      </button>
    </form>
  );
}