import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Anime Japanese Learning Companion",
  description: "Study Japanese anime subtitles in context without timecode clutter.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="ja">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
