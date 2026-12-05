import Link from "next/link";

export default function NotFound() {
  return (
    <div className="mx-auto max-w-lg py-16">
      <h1 className="font-heading text-3xl">页面不存在</h1>
      <p className="mt-2 text-sm text-muted-foreground">这个地址没有对应的页面。</p>
      <Link href="/" className="mt-4 inline-flex rounded-lg bg-primary px-3 py-2 text-sm text-primary-foreground">
        回到概览
      </Link>
    </div>
  );
}
