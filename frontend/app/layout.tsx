import "./globals.css";
import Link from "next/link";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "LLM Inference Platform",
  description: "Unified LLM Inference Service",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-950 text-slate-100">
        <header className="border-b border-slate-800 bg-slate-900">
          <nav className="mx-auto flex max-w-7xl items-center justify-between px-6 py-4">
            <Link
              href="/"
              className="text-lg font-bold tracking-wide text-white"
            >
              LLM Inference Platform
            </Link>

            <div className="flex items-center gap-6 text-sm text-slate-300">
              <Link href="/" className="hover:text-white">
                Home
              </Link>
              <Link href="/chat" className="hover:text-white">
                Chat
              </Link>
              <Link href="/admin" className="hover:text-white">
                Admin
              </Link>
            </div>
          </nav>
        </header>

        <main className="mx-auto max-w-7xl px-6 py-8">
          {children}
        </main>
      </body>
    </html>
  );
}