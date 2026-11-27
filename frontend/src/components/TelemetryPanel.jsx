import React from 'react';
import { Gauge, Clock, Box, Cpu, AlertTriangle, CheckCircle2, ShieldAlert, Sliders } from 'lucide-react';

export default function TelemetryPanel({ result }) {
  if (!result) {
    return (
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-xl">
        <h3 className="text-sm font-semibold text-slate-300 flex items-center gap-2 mb-3">
          <Gauge className="w-4 h-4 text-blue-400" />
          <span>Line-Side Telemetry & Metrics</span>
        </h3>
        <p className="text-xs text-slate-500">Awaiting inspection prediction telemetry...</p>
      </div>
    );
  }

  const {
    anomaly_score,
    image_threshold,
    threshold,
    localization_threshold,
    pixel_threshold,
    threshold_scale = "0-255",
    processing_time_ms,
    prediction,
    bounding_boxes = [],
    model_version,
    request_id,
    latency_breakdown = {},
    debug = {}
  } = result;

  const effectiveImgThresh = image_threshold || threshold;
  const effectiveLocThresh = localization_threshold || pixel_threshold;
  const scorePercentage = Math.min(100, Math.max(0, (anomaly_score / (effectiveImgThresh * 1.5)) * 100));
  const isDefect = prediction === 'DEFECT';

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-xl space-y-5">
      {/* Header */}
      <div className="flex items-center justify-between pb-3 border-b border-slate-800">
        <h3 className="text-sm font-semibold text-slate-200 flex items-center gap-2">
          <Gauge className="w-4 h-4 text-blue-400" />
          <span>Line-Side Inspection Telemetry</span>
        </h3>
        <span className="text-[10px] font-mono text-slate-500 truncate max-w-[120px]" title={request_id}>
          ID: {request_id?.slice(0, 8)}...
        </span>
      </div>

      {/* Primary Result Card */}
      <div className={`p-4 rounded-xl border flex items-center justify-between ${
        isDefect
          ? 'bg-red-950/40 border-red-500/40 text-red-300'
          : 'bg-emerald-950/40 border-emerald-500/40 text-emerald-300'
      }`}>
        <div className="flex items-center space-x-3">
          {isDefect ? (
            <ShieldAlert className="w-8 h-8 text-red-400 shrink-0" />
          ) : (
            <CheckCircle2 className="w-8 h-8 text-emerald-400 shrink-0" />
          )}
          <div>
            <span className="text-[10px] tracking-wider uppercase font-semibold text-slate-400 block">Decision</span>
            <span className="text-lg font-bold tracking-tight">{prediction}</span>
          </div>
        </div>

        <div className="text-right font-mono">
          <span className="text-2xl font-black">{anomaly_score.toFixed(4)}</span>
          <span className="text-[10px] text-slate-400 block">PatchCore Max Score</span>
        </div>
      </div>

      {/* Dual Threshold Telemetry */}
      <div className="bg-slate-950 p-3 rounded-lg border border-slate-800 text-xs space-y-2 font-mono">
        <div className="flex justify-between items-center text-slate-300">
          <span className="flex items-center gap-1.5 text-slate-400">
            <Sliders className="w-3.5 h-3.5 text-blue-400" />
            Image Decision Threshold:
          </span>
          <span className="font-bold text-blue-400">{effectiveImgThresh.toFixed(2)}</span>
        </div>
        <div className="flex justify-between items-center text-slate-300">
          <span className="flex items-center gap-1.5 text-slate-400">
            <Box className="w-3.5 h-3.5 text-emerald-400" />
            CP2 Localization Threshold:
          </span>
          <span className="font-bold text-emerald-400">{effectiveLocThresh} / 255</span>
        </div>
      </div>

      {/* Anomaly Score Gauge Bar */}
      <div>
        <div className="flex items-center justify-between text-xs mb-1">
          <span className="text-slate-400 font-medium">Anomaly Score vs Decision Boundary</span>
          <span className="font-mono text-slate-300">
            {anomaly_score.toFixed(4)} / {effectiveImgThresh.toFixed(2)}
          </span>
        </div>
        <div className="relative w-full h-3 bg-slate-950 rounded-full border border-slate-800 overflow-hidden">
          <div
            className={`h-full transition-all duration-500 ${isDefect ? 'bg-red-500' : 'bg-emerald-500'}`}
            style={{ width: `${scorePercentage}%` }}
          />
          <div className="absolute top-0 bottom-0 w-0.5 bg-blue-400 shadow" style={{ left: `${(effectiveImgThresh / (effectiveImgThresh * 1.5)) * 100}%` }} />
        </div>
      </div>

      {/* Latency Waterfall Breakdown */}
      <div>
        <h4 className="text-xs font-semibold text-slate-300 uppercase tracking-wider flex items-center gap-1.5 mb-2">
          <Clock className="w-3.5 h-3.5 text-blue-400" />
          <span>Inference Latency ({processing_time_ms.toFixed(1)} ms)</span>
        </h4>
        <div className="space-y-1.5 text-xs font-mono bg-slate-950 p-3 rounded-lg border border-slate-800">
          <div className="flex justify-between items-center text-slate-400">
            <span>Preprocessing</span>
            <span className="text-slate-200">{latency_breakdown.preprocessing_ms?.toFixed(1) || 0} ms</span>
          </div>
          <div className="flex justify-between items-center text-slate-400">
            <span>ResNet50 Forward Pass</span>
            <span className="text-slate-200">{latency_breakdown.feature_extraction_ms?.toFixed(1) || 0} ms</span>
          </div>
          <div className="flex justify-between items-center text-slate-400">
            <span>Memory Bank NN Search</span>
            <span className="text-slate-200">{latency_breakdown.nearest_neighbor_ms?.toFixed(1) || 0} ms</span>
          </div>
          <div className="flex justify-between items-center text-slate-400">
            <span>CP2 Localization & Mask</span>
            <span className="text-slate-200">{latency_breakdown.localization_ms?.toFixed(1) || 0} ms</span>
          </div>
        </div>
      </div>

      {/* Component & Filter Stats */}
      {debug?.component_count_before_filter !== undefined && (
        <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-800 text-[11px] font-mono text-slate-400 space-y-1">
          <div className="flex justify-between">
            <span>Components (Pre-Filter):</span>
            <span className="text-slate-200">{debug.component_count_before_filter}</span>
          </div>
          <div className="flex justify-between">
            <span>Components (Post-Filter):</span>
            <span className="text-emerald-400 font-bold">{debug.component_count_after_filter}</span>
          </div>
          <div className="flex justify-between">
            <span>Largest Defect Area:</span>
            <span className="text-slate-200">{debug.largest_component_area} px</span>
          </div>
        </div>
      )}

      {/* Bounding Boxes List */}
      <div>
        <h4 className="text-xs font-semibold text-slate-300 uppercase tracking-wider flex items-center gap-1.5 mb-2">
          <Box className="w-3.5 h-3.5 text-blue-400" />
          <span>Detected Defect Bounding Boxes ({bounding_boxes.length})</span>
        </h4>
        {bounding_boxes.length === 0 ? (
          <p className="text-xs text-slate-500 bg-slate-950 p-2.5 rounded-lg border border-slate-800 text-center">
            No defect contours detected. Image PASS.
          </p>
        ) : (
          <div className="max-h-28 overflow-y-auto space-y-1 bg-slate-950 p-2 rounded-lg border border-slate-800 text-xs font-mono">
            {bounding_boxes.map((box, i) => (
              <div key={i} className="flex justify-between text-slate-300 border-b border-slate-900 pb-1 last:border-0">
                <span>Box #{i + 1}: [{box.x}, {box.y}, {box.width}, {box.height}]</span>
                <span className="text-emerald-400 font-bold">Area: {box.area} px</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
