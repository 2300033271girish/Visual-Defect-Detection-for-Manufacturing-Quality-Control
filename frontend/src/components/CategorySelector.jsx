import React from 'react';
import { Layers, ShieldCheck, Target, Zap } from 'lucide-react';

export default function CategorySelector({ categories, activeCategory, onSelectCategory, onOpenBenchmarks }) {
  const currentCatObj = categories.find((c) => (typeof c === 'object' ? c.id : c) === activeCategory);
  const bench = currentCatObj?.benchmark_metrics;

  return (
    <div className="bg-slate-900/90 border-b border-slate-800 px-6 py-3">
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center space-x-2 text-xs font-semibold text-slate-400 uppercase tracking-wider">
          <Layers className="w-3.5 h-3.5 text-blue-400" />
          <span>Product Categories (15 MVTec AD Benchmarks)</span>
        </div>
        <div className="flex items-center space-x-3 text-xs">
          {bench && (
            <div className="hidden sm:flex items-center space-x-3 text-[11px] text-slate-400 font-mono">
              <span className="flex items-center gap-1">
                <Target className="w-3 h-3 text-emerald-400" />
                AUROC: <strong className="text-emerald-400">{(bench.image_auroc * 100).toFixed(1)}%</strong>
              </span>
              <span className="flex items-center gap-1">
                <ShieldCheck className="w-3 h-3 text-blue-400" />
                Pixel AUROC: <strong className="text-blue-400">{(bench.pixel_auroc * 100).toFixed(1)}%</strong>
              </span>
              <span className="flex items-center gap-1">
                <Zap className="w-3 h-3 text-amber-400" />
                Decision Thresh: <strong className="text-amber-300">{currentCatObj?.image_threshold}</strong>
              </span>
            </div>
          )}
          <button
            onClick={onOpenBenchmarks}
            className="text-[11px] text-blue-400 hover:text-blue-300 underline font-medium cursor-pointer"
          >
            View All 15 Calibrations →
          </button>
        </div>
      </div>

      <div className="flex items-center space-x-2 overflow-x-auto pb-1 scrollbar-thin">
        {categories.map((cat) => {
          const catId = typeof cat === 'object' ? cat.id : cat;
          const catName = typeof cat === 'object' ? cat.name : cat;
          const isLoaded = typeof cat === 'object' ? cat.memory_bank_loaded : true;
          const isSelected = activeCategory === catId;
          const catBench = typeof cat === 'object' ? cat.benchmark_metrics : null;
          const aurocDisplay = catBench?.image_auroc ? `${(catBench.image_auroc * 100).toFixed(0)}%` : null;

          return (
            <button
              key={catId}
              onClick={() => onSelectCategory(catId)}
              className={`flex items-center space-x-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-all whitespace-nowrap border ${
                isSelected
                  ? 'bg-blue-600 border-blue-500 text-white shadow-lg shadow-blue-500/20'
                  : 'bg-slate-800/60 border-slate-700/60 text-slate-300 hover:bg-slate-800 hover:border-slate-600'
              }`}
            >
              <span>{catName}</span>
              {aurocDisplay && (
                <span className={`text-[10px] font-mono px-1 py-0.2 rounded ${
                  isSelected ? 'bg-blue-700 text-blue-100' : 'bg-slate-700/60 text-emerald-400'
                }`}>
                  {aurocDisplay}
                </span>
              )}
              {isLoaded && (
                <span className={`w-1.5 h-1.5 rounded-full ${isSelected ? 'bg-white' : 'bg-emerald-400'}`} />
              )}
            </button>
          );
        })}
      </div>
    </div>
  );
}
