"use client";

import { useState } from "react";
import { Button } from "@/components/ui/button";
import { mediaUrl } from "@/lib/api";
import { categoryName } from "@/lib/labels";
import type { Annotation, Category, ImageRow } from "@/lib/types";

const PALETTE = ["#0e7c66", "#c4622d", "#1e4d8c", "#8a5a2b", "#5c4d7a"];

function colorOf(categoryId: number) {
  return PALETTE[Math.abs(categoryId) % PALETTE.length];
}

function pairs(flat: number[]) {
  const points: string[] = [];
  for (let index = 0; index + 1 < flat.length; index += 2) {
    points.push(`${flat[index]},${flat[index + 1]}`);
  }
  return points.join(" ");
}

export function AnnotationStage({
  image,
  annotations,
  categories,
}: {
  image: ImageRow;
  annotations: Annotation[];
  categories: Category[];
}) {
  const [layers, setLayers] = useState({ bbox: true, segmentation: true, keypoints: true, polyline: true });
  const names = new Map(categories.map((item) => [item.id, item]));
  const toggles = [
    ["bbox", "矩形框"],
    ["segmentation", "分割"],
    ["keypoints", "关键点"],
    ["polyline", "折线"],
  ] as const;

  return (
    <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_18rem]">
      <div className="overflow-hidden rounded-xl border border-border bg-[#efeae2]">
        <div className="flex flex-wrap gap-2 border-b border-border bg-card px-3 py-2">
          {toggles.map(([key, label]) => (
            <Button
              key={key}
              size="sm"
              variant={layers[key] ? "default" : "outline"}
              onClick={() => setLayers((current) => ({ ...current, [key]: !current[key] }))}
            >
              {label}
            </Button>
          ))}
        </div>
        <svg viewBox={`0 0 ${image.width} ${image.height}`} className="h-auto w-full">
          <image href={mediaUrl(image.url)} width={image.width} height={image.height} />
          {annotations.map((ann) => {
            const color = colorOf(ann.category_id);
            const derived = ann.derived_fields?.includes("bbox");
            return (
              <g key={ann.id}>
                {layers.segmentation && Array.isArray(ann.segmentation)
                  ? ann.segmentation.map((poly, index) => (
                      <polygon key={index} points={pairs(poly)} fill={color} fillOpacity={0.22} stroke={color} strokeWidth={1.5} />
                    ))
                  : null}
                {layers.polyline && ann.polyline ? (
                  <polyline points={pairs(ann.polyline)} fill="none" stroke={color} strokeWidth={2.5} strokeLinejoin="round" strokeLinecap="round" />
                ) : null}
                {layers.bbox && ann.bbox ? (
                  <rect
                    x={ann.bbox[0]}
                    y={ann.bbox[1]}
                    width={ann.bbox[2]}
                    height={ann.bbox[3]}
                    fill="none"
                    stroke={color}
                    strokeWidth={derived ? 1.5 : 2}
                    strokeDasharray={derived ? "5 3" : undefined}
                  />
                ) : null}
                {layers.keypoints && ann.keypoints ? <Keypoints ann={ann} category={names.get(ann.category_id)} color={color} /> : null}
              </g>
            );
          })}
        </svg>
      </div>
      <div className="grid content-start gap-2">
        {annotations.length === 0 ? <p className="text-sm text-muted-foreground">这张图片在当前视图里没有标注。</p> : null}
        {annotations.map((ann) => {
          const category = names.get(ann.category_id);
          return (
            <div key={ann.id} className="rounded-lg border border-border bg-card px-3 py-2 text-sm">
              <div className="flex items-center gap-2">
                <span className="size-2.5 rounded-full" style={{ background: colorOf(ann.category_id) }} />
                <span className="font-medium">{category ? categoryName(category.name) : `类别 ${ann.category_id}`}</span>
              </div>
              <div className="mt-1 text-xs text-muted-foreground">
                #{ann.id}
                {ann.bbox ? " · 框" : ""}
                {Array.isArray(ann.segmentation) ? " · 多边形" : ann.segmentation ? " · RLE" : ""}
                {ann.keypoints ? " · 关键点" : ""}
                {ann.polyline ? " · 折线" : ""}
                {ann.derived_fields?.includes("bbox") ? ` · 框由${sourceName(ann.bbox_source)}派生` : ""}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function sourceName(source?: string) {
  if (source === "segmentation") return "分割";
  if (source === "polyline") return "折线";
  if (source === "keypoints") return "关键点";
  return "几何";
}

function Keypoints({ ann, category, color }: { ann: Annotation; category?: Category; color: string }) {
  const points = ann.keypoints ?? [];
  const skeleton = category?.skeleton ?? [];
  const coords: Array<[number, number, number]> = [];
  for (let index = 0; index + 2 < points.length; index += 3) {
    coords.push([points[index], points[index + 1], points[index + 2]]);
  }
  return (
    <g>
      {skeleton.map((edge, index) => {
        const from = coords[edge[0] - 1];
        const to = coords[edge[1] - 1];
        if (!from || !to || from[2] === 0 || to[2] === 0) return null;
        return <line key={index} x1={from[0]} y1={from[1]} x2={to[0]} y2={to[1]} stroke={color} strokeWidth={1.4} />;
      })}
      {coords.map(([x, y, visible], index) =>
        visible > 0 ? <circle key={index} cx={x} cy={y} r={visible === 1 ? 2 : 2.6} fill={color} stroke="#fbf8f2" strokeWidth={0.6} /> : null,
      )}
    </g>
  );
}
