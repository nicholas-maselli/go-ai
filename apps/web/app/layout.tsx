import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Go AI",
  description: "A small Go game and AI playground built with Python and Next.js.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}

