import React, { useRef, useState } from 'react';
import {
  Contrast,
  Flame,
  Maximize2,
  RotateCcw,
  SunMedium,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { getImageFileUrl } from '@/services/api';

interface RegionProposal {
  x: number;
  y: number;
  width: number;
  height: number;
  importance_score: number;
}

export function MedicalImageCanvas({
  imageId,
  filename,
  hasHeatmap = false,
  regionProposals = [],
  heightClass = 'h-[460px]',
}: {
  imageId: number;
  filename: string;
  hasHeatmap?: boolean;
  regionProposals?: RegionProposal[];
  heightClass?: string;
}) {
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const dragStart = useRef({ x: 0, y: 0 });

  const [brightness, setBrightness] = useState(100);
  const [contrast, setContrast] = useState(100);
  const [inverted, setInverted] = useState(false);
  const [showHeatmap, setShowHeatmap] = useState(false);
  const [showRois, setShowRois] = useState(false);

  const resetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setBrightness(100);
    setContrast(100);
    setInverted(false);
  };

  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const delta = e.deltaY < 0 ? 0.15 : -0.15;
    setZoom((z) => Math.min(5, Math.max(0.5, Number((z + delta).toFixed(2)))));
  };

  const handleMouseDown = (e: React.MouseEvent) => {
    setDragging(true);
    dragStart.current = { x: e.clientX - pan.x, y: e.clientY - pan.y };
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    if (!dragging) return;
    setPan({ x: e.clientX - dragStart.current.x, y: e.clientY - dragStart.current.y });
  };

  const handleMouseUp = () => setDragging(false);

  const imgSrc = getImageFileUrl(imageId, { heatmap: showHeatmap && hasHeatmap });

  return (
    <div className="flex flex-col overflow-hidden rounded-xl border border-slate-800 bg-slate-950 text-slate-200 shadow-lg">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 bg-navy-950 px-3 py-2 text-xs">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(5, Number((z + 0.25).toFixed(2))))}
            className="rounded bg-navy-800 px-2 py-1 hover:bg-navy-700"
            title="Zoom In"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))}
            className="rounded bg-navy-800 px-2 py-1 hover:bg-navy-700"
            title="Zoom Out"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <span className="px-1.5 font-mono text-[11px] text-sky-300">{Math.round(zoom * 100)}%</span>
          <button
            type="button"
            onClick={() => setInverted((v) => !v)}
            className={`rounded px-2 py-1 ${
              inverted ? 'bg-medical-600 text-white' : 'bg-navy-800 hover:bg-navy-700'
            }`}
            title="Invert Grayscale (I)"
          >
            Invert
          </button>
          {hasHeatmap && (
            <button
              type="button"
              onClick={() => setShowHeatmap((v) => !v)}
              className={`inline-flex items-center gap-1 rounded px-2 py-1 ${
                showHeatmap ? 'bg-amber-600 text-white' : 'bg-navy-800 hover:bg-navy-700'
              }`}
              title="Toggle Grad-CAM Gradient Saliency Overlay"
            >
              <Flame className="h-3.5 w-3.5" />
              Grad-CAM
            </button>
          )}
          {regionProposals.length > 0 && (
            <button
              type="button"
              onClick={() => setShowRois((v) => !v)}
              className={`inline-flex items-center gap-1 rounded px-2 py-1 ${
                showRois ? 'bg-teal-600 text-white' : 'bg-navy-800 hover:bg-navy-700'
              }`}
              title="Toggle Informative Region Proposals"
            >
              <Maximize2 className="h-3.5 w-3.5" />
              ROI ({regionProposals.length})
            </button>
          )}
          <button
            type="button"
            onClick={resetView}
            className="inline-flex items-center gap-1 rounded bg-navy-800 px-2 py-1 hover:bg-navy-700"
            title="Reset View"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <label className="flex items-center gap-1.5 text-[11px] text-slate-300">
            <SunMedium className="h-3.5 w-3.5 text-sky-400" />
            <span>Bright</span>
            <input
              type="range"
              min={50}
              max={200}
              value={brightness}
              onChange={(e) => setBrightness(Number(e.target.value))}
              className="w-20 accent-sky-400"
            />
          </label>
          <label className="flex items-center gap-1.5 text-[11px] text-slate-300">
            <Contrast className="h-3.5 w-3.5 text-teal-400" />
            <span>Contrast</span>
            <input
              type="range"
              min={50}
              max={220}
              value={contrast}
              onChange={(e) => setContrast(Number(e.target.value))}
              className="w-20 accent-teal-400"
            />
          </label>
        </div>
      </div>

      {/* Radiology Viewport */}
      <div
        className={`relative flex ${heightClass} w-full cursor-grab items-center justify-center overflow-hidden bg-black select-none active:cursor-grabbing`}
        onWheel={handleWheel}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
      >
        <div
          className="relative"
          style={{
            transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
            transition: dragging ? 'none' : 'transform 120ms ease-out',
          }}
        >
          <img
            src={imgSrc}
            alt={filename}
            draggable={false}
            className="max-h-[420px] max-w-full rounded object-contain"
            style={{
              filter: `brightness(${brightness}%) contrast(${contrast}%) ${
                inverted ? 'invert(100%)' : ''
              }`,
            }}
          />
          {showRois &&
            regionProposals.map((roi, idx) => (
              <div
                key={idx}
                className="pointer-events-none absolute border-2 border-teal-400 bg-teal-400/10"
                style={{
                  left: `${(roi.x / 128) * 100}%`,
                  top: `${(roi.y / 128) * 100}%`,
                  width: `${(roi.width / 128) * 100}%`,
                  height: `${(roi.height / 128) * 100}%`,
                }}
              >
                <span className="bg-teal-600/90 px-1 text-[9px] font-mono text-white">
                  ROI#{idx + 1} ({roi.importance_score.toFixed(2)})
                </span>
              </div>
            ))}
        </div>

        <div className="pointer-events-none absolute bottom-2 left-3 rounded bg-black/70 px-2 py-1 font-mono text-[10px] text-slate-300">
          {filename} · Scroll to zoom · Drag to pan
        </div>
      </div>
    </div>
  );
}
