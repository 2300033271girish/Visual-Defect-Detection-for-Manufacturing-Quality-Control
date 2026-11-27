import React from 'react';
import { Activity, ShieldCheck, AlertTriangle, Cpu, Award } from 'lucide-react';

export default function StatusHeader({ health, activeCategory, onOpenBenchmarks }) {
  const isHealthy = health && health.status === 'ok';
  
  return (
    <header className="bg-slate-900 border-b border-slate-800 px-6 py-4 flex flex-wrap items-center justify-between gap-4">
      <div className="flex items-center space-x-3">
        <div className="p-2 bg-blue-600/20 text-blue-400 rounded-lg border border-blue-500/30">
          <Activity className="w-6 h-6" />
        </div>
        <div>
          <h1 className="text-xl font-bold tracking-tight text-white flex items-center gap-2">
            AIML-26 <span className="text-xs bg-slate-800 text-blue-400 px-2 py-0.5 rounded font-mono border border-slate-700">Line-Side Inspector</span>
          </h1>
          <p className="text-xs text-slate-400">Visual Defect Detection & Localization System (MVTec AD)</p>
        </div>
      </div>

      <div className="flex items-center space-x-3 text-sm">
        {/* 15-Category Benchmarks Button */}
        <button
          onClick={onOpenBenchmarks}
          className="flex items-center space-x-2 bg-gradient-to-r from-blue-900/40 to-indigo-900/40 hover:from-blue-800/60 hover:to-indigo-800/60 text-blue-300 hover:text-white px-3 py-1.5 rounded-md border border-blue-500/30 transition-all shadow-sm text-xs font-medium"
        >
          <Award className="w-4 h-4 text-blue-400" />
          <span>15-Category Benchmarks</span>
        </button>

        {/* Active Category */}
        <div className="flex items-center space-x-2 bg-slate-800/80 px-3 py-1.5 rounded-md border border-slate-700">
          <span className="text-xs text-slate-400">Category:</span>
          <span className="font-semibold text-blue-400 capitalize">{activeCategory || 'None'}</span>
        </div>

        {/* Model Version */}
        <div className="flex items-center space-x-2 bg-slate-800/80 px-3 py-1.5 rounded-md border border-slate-700 font-mono text-xs">
          <Cpu className="w-3.5 h-3.5 text-slate-400" />
          <span className="text-slate-300">{health?.version || 'patchcore_v1_cp2'}</span>
        </div>

        {/* System Health Badge */}
        <div className={`flex items-center space-x-2 px-3 py-1.5 rounded-md border text-xs font-medium ${
          isHealthy 
            ? 'bg-emerald-950/60 border-emerald-500/30 text-emerald-400' 
            : 'bg-amber-950/60 border-amber-500/30 text-amber-400'
        }`}>
          {isHealthy ? <ShieldCheck className="w-4 h-4 text-emerald-400" /> : <AlertTriangle className="w-4 h-4 text-amber-400" />}
          <span>{isHealthy ? 'SYSTEM OPERATIONAL' : 'DEGRADED MODE'}</span>
        </div>
      </div>
    </header>
  );
}
