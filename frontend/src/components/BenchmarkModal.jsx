import React from 'react';
import { X, Award, BarChart3, Clock, CheckCircle2, Sliders, ExternalLink } from 'lucide-react';

export default function BenchmarkModal({ isOpen, onClose, benchmarks, activeCategory, onSelectCategory }) {
  if (!isOpen) return null;

  const meanStats = {
    meanImageAuroc: (benchmarks.reduce((acc, b) => acc + (b.image_AUROC || 0), 0) / (benchmarks.length || 1) * 100).toFixed(2),
    meanPixelAuroc: (benchmarks.reduce((acc, b) => acc + (b.pixel_AUROC_sampled || 0), 0) / (benchmarks.length || 1) * 100).toFixed(2),
    meanIoU: (benchmarks.reduce((acc, b) => acc + (b.mean_IoU_defective || 0), 0) / (benchmarks.length || 1) * 100).toFixed(2),
    meanDice: (benchmarks.reduce((acc, b) => acc + (b.mean_Dice_defective || 0), 0) / (benchmarks.length || 1) * 100).toFixed(2),
    meanP50Latency: (benchmarks.reduce((acc, b) => acc + (b.latency_P50_ms || 0), 0) / (benchmarks.length || 1)).toFixed(1),
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/80 backdrop-blur-sm animate-in fade-in duration-200">
      <div className="bg-slate-900 border border-slate-700/80 rounded-2xl w-full max-w-6xl max-h-[90vh] flex flex-col shadow-2xl overflow-hidden">
        {/* Header */}
        <div className="px-6 py-4 border-b border-slate-800 flex items-center justify-between bg-slate-900/90">
          <div className="flex items-center space-x-3">
            <div className="p-2 bg-blue-500/20 text-blue-400 rounded-lg border border-blue-500/30">
              <Award className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-lg font-bold text-white flex items-center gap-2">
                MVTec AD — Final 15-Category Benchmark & Calibration
                <span className="text-xs font-mono font-normal px-2 py-0.5 rounded bg-blue-500/10 text-blue-400 border border-blue-500/30">
                  Colab Source of Truth
                </span>
              </h2>
              <p className="text-xs text-slate-400">
                PatchCore-style Layer2 + Layer3 feature fusion evaluated across all 3,629 training & 1,725 test images
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 text-slate-400 hover:text-white rounded-lg hover:bg-slate-800 transition-colors"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Global Summary Metric Cards */}
        <div className="grid grid-cols-2 md:grid-cols-5 gap-3 p-5 bg-slate-950/40 border-b border-slate-800">
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-3">
            <div className="text-[11px] text-slate-400 font-medium">Mean Image AUROC</div>
            <div className="text-xl font-bold font-mono text-emerald-400 mt-1">{meanStats.meanImageAuroc}%</div>
            <div className="text-[10px] text-slate-500">Normal vs Defective separation</div>
          </div>
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-3">
            <div className="text-[11px] text-slate-400 font-medium">Mean Pixel AUROC</div>
            <div className="text-xl font-bold font-mono text-blue-400 mt-1">{meanStats.meanPixelAuroc}%</div>
            <div className="text-[10px] text-slate-500">Defect segmentation accuracy</div>
          </div>
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-3">
            <div className="text-[11px] text-slate-400 font-medium">Mean Defect IoU</div>
            <div className="text-xl font-bold font-mono text-indigo-400 mt-1">{meanStats.meanIoU}%</div>
            <div className="text-[10px] text-slate-500">Defect overlap accuracy</div>
          </div>
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-3">
            <div className="text-[11px] text-slate-400 font-medium">Mean Defect Dice</div>
            <div className="text-xl font-bold font-mono text-purple-400 mt-1">{meanStats.meanDice}%</div>
            <div className="text-[10px] text-slate-500">F1 segmentation metric</div>
          </div>
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-3">
            <div className="text-[11px] text-slate-400 font-medium">Mean P50 Latency</div>
            <div className="text-xl font-bold font-mono text-amber-400 mt-1">{meanStats.meanP50Latency} ms</div>
            <div className="text-[10px] text-slate-500">Real-time inspection speed</div>
          </div>
        </div>

        {/* Benchmarks Table */}
        <div className="flex-1 overflow-auto p-5 scrollbar-thin">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-[11px] text-slate-400 uppercase tracking-wider bg-slate-950/60 sticky top-0 z-10">
                <th className="py-2.5 px-3">Category</th>
                <th className="py-2.5 px-3">Status</th>
                <th className="py-2.5 px-3 font-mono">Image AUROC</th>
                <th className="py-2.5 px-3 font-mono">Pixel AUROC</th>
                <th className="py-2.5 px-3 font-mono">Mean IoU</th>
                <th className="py-2.5 px-3 font-mono">Mean Dice</th>
                <th className="py-2.5 px-3 font-mono">Image Thresh</th>
                <th className="py-2.5 px-3 font-mono">Pixel Thresh</th>
                <th className="py-2.5 px-3 font-mono">Latency (P50)</th>
                <th className="py-2.5 px-3 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {benchmarks.map((row) => {
                const isSelected = activeCategory === row.category;
                const imgAuroc = (row.image_AUROC * 100).toFixed(1);
                const pixAuroc = (row.pixel_AUROC_sampled * 100).toFixed(1);
                const iou = (row.mean_IoU_defective * 100).toFixed(1);
                const dice = (row.mean_Dice_defective * 100).toFixed(1);

                return (
                  <tr
                    key={row.category}
                    className={`transition-colors ${
                      isSelected ? 'bg-blue-950/30 font-medium' : 'hover:bg-slate-800/40'
                    }`}
                  >
                    <td className="py-3 px-3 font-semibold text-white capitalize flex items-center gap-2">
                      <span className={`w-2 h-2 rounded-full ${isSelected ? 'bg-blue-400' : 'bg-emerald-400'}`} />
                      {row.category}
                    </td>
                    <td className="py-3 px-3">
                      <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                        COMPLETED
                      </span>
                    </td>
                    <td className="py-3 px-3 font-mono text-emerald-400 font-semibold">{imgAuroc}%</td>
                    <td className="py-3 px-3 font-mono text-blue-400">{pixAuroc}%</td>
                    <td className="py-3 px-3 font-mono text-slate-300">{iou}%</td>
                    <td className="py-3 px-3 font-mono text-slate-300">{dice}%</td>
                    <td className="py-3 px-3 font-mono text-amber-300">
                      {row.image_threshold?.toFixed(4)}
                    </td>
                    <td className="py-3 px-3 font-mono text-indigo-300">
                      {row.category === 'bottle' ? '180 (0-255)' : row.pixel_threshold?.toFixed(4)}
                    </td>
                    <td className="py-3 px-3 font-mono text-slate-400">
                      {row.latency_P50_ms ? `${row.latency_P50_ms.toFixed(1)} ms` : '—'}
                    </td>
                    <td className="py-3 px-3 text-right">
                      <button
                        onClick={() => {
                          onSelectCategory(row.category);
                          onClose();
                        }}
                        className={`px-2.5 py-1 rounded text-[11px] font-medium transition-all ${
                          isSelected
                            ? 'bg-blue-600 text-white shadow-md shadow-blue-500/20'
                            : 'bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700'
                        }`}
                      >
                        {isSelected ? 'Active' : 'Select'}
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* Footer */}
        <div className="px-6 py-3 border-t border-slate-800 bg-slate-900/90 flex items-center justify-between text-xs text-slate-400">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 text-emerald-400" />
            <span>Calibrated with 99.5% pixel quantile & 99.0% image quantile normal-only validation</span>
          </div>
          <button
            onClick={onClose}
            className="px-4 py-1.5 bg-slate-800 hover:bg-slate-700 text-white rounded-lg text-xs font-medium border border-slate-700 transition-colors"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
