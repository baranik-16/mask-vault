import {
  redirect,
} from "next/navigation";

import {
  LoginForm,
} from "@/features/auth/login-form";

import {
  hasValidSession,
} from "@/lib/auth";

export default async function LoginPage() {
  if (
    await hasValidSession()
  ) {
    redirect("/");
  }

  return (
    <main className="loginPage">
      <LoginForm />
    </main>
  );
}