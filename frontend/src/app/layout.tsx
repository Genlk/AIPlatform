import type { Metadata } from "next";
import { Shell } from "@/components/shell";
import "./globals.css";

export const metadata: Metadata = {
  title: "KMLOPS",
  description: "本地可部署的通用机器学习平台：数据集、训练、ONNX 与芯片转换。",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="zh-CN">
      <body className="antialiased">
        <Shell>{children}</Shell>
      </body>
    </html>
  );
}
