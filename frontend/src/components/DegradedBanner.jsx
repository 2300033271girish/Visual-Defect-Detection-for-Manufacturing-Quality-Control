import React from 'react';
import { AlertTriangle, RefreshCw } from 'lucide-react';

export default function DegradedBanner({ message }) {
  if (!message) return null;

  return (
    <div className="bg-amber-950/80 border-b border-amber-500/40 px-6 py-3 text-amber-200 text-xs flex items-center justify-between">
      <div className="flex items-center space-x-2">
        <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
        <span className="font-semibold uppercase tracking-wide text-amber-400">Degraded Mode Alert:</span>
        <span>{message}</span>
      </div>
      <div className="text-[10px] text-amber-400/80 font-mono">
        System is running safely in fallback mode.
      </div>
    </div>
  );
}
