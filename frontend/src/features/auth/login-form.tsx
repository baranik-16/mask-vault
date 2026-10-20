"use client";

import { FormEvent, useState } from "react";
import { useRouter } from "next/navigation";

type Mode = "login" | "signup";

export function LoginForm() {
  const router = useRouter();
  const [mode, setMode] = useState<Mode>("login");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [confirmation, setConfirmation] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  function switchMode(next: Mode) {
    setMode(next);
    setPassword("");
    setConfirmation("");
    setError(null);
    setSuccess(null);
  }

  async function submit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    if (loading) return;
    if (mode === "signup" && password !== confirmation) {
      setError("Passwords do not match.");
      return;
    }
    setLoading(true);
    setError(null);
    setSuccess(null);
    try {
      const response = await fetch(`/api/auth/${mode}`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ username, password }),
      });
      if (!response.ok) {
        const payload = await response.json().catch(() => null) as { detail?: string } | null;
        throw new Error(payload?.detail ?? `Request failed (${response.status}).`);
      }
      if (mode === "signup") {
        setMode("login");
        setPassword("");
        setConfirmation("");
        setSuccess("Account created. Sign in using your new credentials.");
      } else {
        router.replace("/");
        router.refresh();
      }
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Request failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <form className="loginCard" onSubmit={submit}>
      <div>
        <p className="eyebrow">Secure document workspace</p>
        <h1 className="loginTitle">Mask-Vault</h1>
        <p className="loginCopy">
          {mode === "signup" ? "Create a private document workspace. No email address required."
            : "Sign in to access your private document processing workspace."}
        </p>
      </div>
      <label className="loginField">
        Username
        <input autoComplete="username" value={username} maxLength={32} required
          onChange={event => setUsername(event.target.value)}
          pattern="[A-Za-z][A-Za-z0-9_.-]{2,31}"
          title="3–32 characters: start with a letter, then letters, numbers, dots, underscores or hyphens." />
      </label>
      <label className="loginField">
        Password
        <input type="password" value={password} required
          minLength={mode === "signup" ? 12 : undefined}
          autoComplete={mode === "signup" ? "new-password" : "current-password"}
          onChange={event => setPassword(event.target.value)} />
      </label>
      {mode === "signup" ? <label className="loginField">
        Confirm password
        <input type="password" value={confirmation} required minLength={12}
          autoComplete="new-password" onChange={event => setConfirmation(event.target.value)} />
      </label> : null}
      {mode === "signup" ? <p className="loginCopy" style={{ fontSize: "0.85rem" }}>
        Use at least 12 characters. Keep your password safe: password recovery is not yet available.
      </p> : null}
      {error ? <p className="formError" role="alert">{error}</p> : null}
      {success ? <p className="formSuccess" role="status">{success}</p> : null}
      <button className="primaryButton" type="submit" disabled={loading}>
        {loading ? "Please wait..." : mode === "signup" ? "Create account" : "Sign in"}
      </button>
      <button className="authSwitchButton" type="button" disabled={loading}
        onClick={() => switchMode(mode === "login" ? "signup" : "login")}>
        {mode === "login" ? "New to Mask-Vault? Create an account" : "Already have an account? Sign in"}
      </button>
    </form>
  );
}
