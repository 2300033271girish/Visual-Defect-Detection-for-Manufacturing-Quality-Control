import React, { useState } from 'react';
import { Eye, Layers, CheckCircle, AlertOctagon, Wrench } from 'lucide-react';

export default function InspectionViewer({ result, originalImagePreview }) {
  const [activeTab, setActiveTab] = useState('overlay');
  const [showDiagnostics, setShowDiagnostics] = useState(false);

  if (!result) {
    return (
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-8 text-center flex flex-col items-center justify-center min-h-[380px]">
        <div className="p-4 bg-slate-800/60 rounded-full text-slate-500 mb-3 border border-slate-700">
          <Eye className="w-8 h-8" />
        </div>
        <h3 className="text-base font-semibold text-slate-300">No Inspection Performed Yet</h3>
        <p className="text-xs text-slate-500 max-w-sm mt-1">
          Select a product category, upload a target image, and click "Run Inspection" to view visual defect localization.
        </p>
      </div>
    );
  }

  const { heatmap_url, mask_url, overlay_url, prediction, category, debug } = result;
  const stages = debug?.stages || {};

  const getActiveImageUrl = () => {
    if (stages[activeTab]) {
      return stages[activeTab];
    }
    switch (activeTab) {
      case 'overlay':
        return overlay_url || originalImagePreview;
      case 'heatmap':
        return heatmap_url || originalImagePreview;
      case 'mask':
        return mask_url || originalImagePreview;
      case 'original':
      default:
        return originalImagePreview;
    }
  };

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-xl flex flex-col justify-between">
      {/* Header & Tabs */}
      <div>
        <div className="flex flex-wrap items-center justify-between pb-3 border-b border-slate-800 gap-2">
          <div className="flex items-center space-x-2">
            <Layers className="w-4 h-4 text-blue-400" />
            <h3 className="text-sm font-semibold text-slate-200 uppercase tracking-wide">
              Visual Canvas ({category})
            </h3>
          </div>

          <div className="flex items-center space-x-1">
            <div className="flex items-center space-x-1 bg-slate-950 p-1 rounded-lg border border-slate-800">
              <button
                onClick={() => setActiveTab('overlay')}
                className={`px-2.5 py-1 rounded text-xs font-medium transition-all ${
                  activeTab === 'overlay' ? 'bg-blue-600 text-white shadow' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Overlay
              </button>
              <button
                onClick={() => setActiveTab('heatmap')}
                className={`px-2.5 py-1 rounded text-xs font-medium transition-all ${
                  activeTab === 'heatmap' ? 'bg-blue-600 text-white shadow' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Heatmap
              </button>
              <button
                onClick={() => setActiveTab('mask')}
                className={`px-2.5 py-1 rounded text-xs font-medium transition-all ${
                  activeTab === 'mask' ? 'bg-blue-600 text-white shadow' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Defect Mask
              </button>
              <button
                onClick={() => setActiveTab('original')}
                className={`px-2.5 py-1 rounded text-xs font-medium transition-all ${
                  activeTab === 'original' ? 'bg-blue-600 text-white shadow' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Original
              </button>
            </div>

            {stages.normalized_255 && (
              <button
                onClick={() => setShowDiagnostics(!showDiagnostics)}
                className={`px-2.5 py-1.5 rounded-lg border text-xs font-medium flex items-center gap-1 transition-all ${
                  showDiagnostics
                    ? 'bg-amber-600/20 border-amber-500/50 text-amber-300'
                    : 'bg-slate-950 border-slate-800 text-slate-400 hover:text-slate-200'
                }`}
                title="Toggle CP2 Diagnostic Pipeline Stages"
              >
                <Wrench className="w-3.5 h-3.5" />
                <span>Debug</span>
              </button>
            )}
          </div>
        </div>

        {/* Visual Debug Stage Bar */}
        {showDiagnostics && stages.normalized_255 && (
          <div className="mt-3 p-2 bg-slate-950 rounded-lg border border-amber-500/30 flex flex-wrap gap-1 text-[11px] font-mono">
            <span className="text-amber-400 font-semibold px-2 py-0.5 flex items-center">CP2 Stages:</span>
            {[
              { id: 'continuous_raw', label: '1. Raw Map' },
              { id: 'smoothed', label: '2. Gaussian Blur (7x7)' },
              { id: 'normalized_255', label: '3. Normalized [0-255]' },
              { id: 'mask_pre_morphology', label: '4. Mask Pre-Morph' },
              { id: 'mask_post_morphology', label: '5. Mask Post-Morph (5x5)' },
              { id: 'final_overlay', label: '6. Final Contours' }
            ].map((st) => (
              <button
                key={st.id}
                onClick={() => setActiveTab(st.id)}
                className={`px-2 py-1 rounded border transition-all ${
                  activeTab === st.id
                    ? 'bg-amber-500 text-slate-950 font-bold border-amber-400 shadow'
                    : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                }`}
              >
                {st.label}
              </button>
            ))}
          </div>
        )}

        {/* Display Image Canvas */}
        <div className="relative mt-4 bg-slate-950 rounded-xl border border-slate-800 p-3 flex items-center justify-center min-h-[320px] overflow-hidden">
          <img
            src={getActiveImageUrl()}
            alt={`Inspection result ${activeTab}`}
            className="max-h-[380px] w-auto object-contain rounded-lg shadow-inner"
          />

          {/* Decision Overlay Badge */}
          <div className="absolute top-4 left-4">
            {prediction === 'PASS' ? (
              <span className="flex items-center space-x-1.5 px-3 py-1 bg-emerald-950/90 border border-emerald-500/50 text-emerald-400 text-xs font-bold rounded-lg shadow-lg backdrop-blur">
                <CheckCircle className="w-4 h-4" />
                <span>PASS</span>
              </span>
            ) : prediction === 'DEFECT' ? (
              <span className="flex items-center space-x-1.5 px-3 py-1 bg-red-950/90 border border-red-500/50 text-red-400 text-xs font-bold rounded-lg shadow-lg backdrop-blur">
                <AlertOctagon className="w-4 h-4" />
                <span>DEFECT DETECTED</span>
              </span>
            ) : (
              <span className="flex items-center space-x-1.5 px-3 py-1 bg-amber-950/90 border border-amber-500/50 text-amber-400 text-xs font-bold rounded-lg shadow-lg backdrop-blur">
                <span>DEGRADED STATE</span>
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Grid Thumbnail Bar */}
      <div className="mt-4 grid grid-cols-4 gap-2 pt-3 border-t border-slate-800/80">
        <button
          onClick={() => setActiveTab('overlay')}
          className={`p-1 rounded-lg border text-center transition-all ${
            activeTab === 'overlay' ? 'border-blue-500 bg-blue-500/10' : 'border-slate-800 hover:border-slate-700'
          }`}
        >
          <img src={overlay_url || originalImagePreview} alt="Overlay" className="h-12 w-full object-cover rounded" />
          <span className="text-[10px] text-slate-400 block mt-1 font-medium">Overlay</span>
        </button>

        <button
          onClick={() => setActiveTab('heatmap')}
          className={`p-1 rounded-lg border text-center transition-all ${
            activeTab === 'heatmap' ? 'border-blue-500 bg-blue-500/10' : 'border-slate-800 hover:border-slate-700'
          }`}
        >
          <img src={heatmap_url || originalImagePreview} alt="Heatmap" className="h-12 w-full object-cover rounded" />
          <span className="text-[10px] text-slate-400 block mt-1 font-medium">Heatmap</span>
        </button>

        <button
          onClick={() => setActiveTab('mask')}
          className={`p-1 rounded-lg border text-center transition-all ${
            activeTab === 'mask' ? 'border-blue-500 bg-blue-500/10' : 'border-slate-800 hover:border-slate-700'
          }`}
        >
          <img src={mask_url || originalImagePreview} alt="Mask" className="h-12 w-full object-cover rounded" />
          <span className="text-[10px] text-slate-400 block mt-1 font-medium">Defect Mask</span>
        </button>

        <button
          onClick={() => setActiveTab('original')}
          className={`p-1 rounded-lg border text-center transition-all ${
            activeTab === 'original' ? 'border-blue-500 bg-blue-500/10' : 'border-slate-800 hover:border-slate-700'
          }`}
        >
          <img src={originalImagePreview} alt="Original" className="h-12 w-full object-cover rounded" />
          <span className="text-[10px] text-slate-400 block mt-1 font-medium">Original</span>
        </button>
      </div>
    </div>
  );
}
