import React, { useState, useEffect } from 'react';
import StatusHeader from './components/StatusHeader';
import CategorySelector from './components/CategorySelector';
import ImageUploader from './components/ImageUploader';
import InspectionViewer from './components/InspectionViewer';
import TelemetryPanel from './components/TelemetryPanel';
import DegradedBanner from './components/DegradedBanner';
import BenchmarkModal from './components/BenchmarkModal';
import { fetchHealth, fetchCategories, fetchBenchmarks, postPrediction } from './api/client';

export default function App() {
  const [health, setHealth] = useState(null);
  const [categories, setCategories] = useState([]);
  const [benchmarks, setBenchmarks] = useState([]);
  const [isBenchmarkOpen, setIsBenchmarkOpen] = useState(false);
  const [activeCategory, setActiveCategory] = useState('bottle');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [originalImagePreview, setOriginalImagePreview] = useState(null);

  useEffect(() => {
    loadSystemInfo();
  }, []);

  const loadSystemInfo = async () => {
    try {
      const healthData = await fetchHealth();
      setHealth(healthData);

      const catData = await fetchCategories();
      setCategories(catData.categories || []);
      if (catData.categories && catData.categories.length > 0) {
        setActiveCategory(catData.categories[0].id);
      }

      try {
        const benchData = await fetchBenchmarks();
        setBenchmarks(benchData || []);
      } catch (e) {
        console.warn('Could not load benchmarks:', e);
      }
    } catch (err) {
      console.error('Failed to connect to backend:', err);
      setError('Backend connection offline. Please ensure FastAPI backend is running at http://localhost:8000');
    }
  };

  const handleAnalyze = async (file, imageThreshold = null, pixelThreshold = null) => {
    setLoading(true);
    setError(null);

    // Save local object URL for previewing original image
    const objUrl = URL.createObjectURL(file);
    setOriginalImagePreview(objUrl);

    try {
      const response = await postPrediction(file, activeCategory, imageThreshold, pixelThreshold);
      setResult(response);
    } catch (err) {
      console.error('Inference error:', err);
      setError(err.message || 'Failed to execute PatchCore defect prediction.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      {/* Header */}
      <StatusHeader
        health={health}
        activeCategory={activeCategory}
        onOpenBenchmarks={() => setIsBenchmarkOpen(true)}
      />

      {/* Category Selection Bar */}
      <CategorySelector
        categories={categories}
        activeCategory={activeCategory}
        onSelectCategory={(catId) => {
          setActiveCategory(catId);
          setResult(null);
          setError(null);
        }}
        onOpenBenchmarks={() => setIsBenchmarkOpen(true)}
      />

      {/* Degraded State Banner if backend missing model or error */}
      {result?.degraded_mode && (
        <DegradedBanner message={result.status_message} />
      )}

      {/* Connection Error Banner */}
      {error && (
        <div className="bg-red-950/90 border-b border-red-500/50 px-6 py-3 text-red-200 text-xs flex items-center justify-between">
          <span>{error}</span>
          <button
            onClick={loadSystemInfo}
            className="bg-red-900 hover:bg-red-800 text-white px-2.5 py-1 rounded font-semibold"
          >
            Retry Connection
          </button>
        </div>
      )}

      {/* Main Content Layout */}
      <main className="flex-1 p-6 max-w-7xl w-full mx-auto grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: Image Input Dropzone & Controls */}
        <div className="lg:col-span-4 space-y-6">
          <ImageUploader
            onAnalyze={handleAnalyze}
            loading={loading}
            activeCategory={activeCategory}
          />
        </div>

        {/* Middle Column: Interactive Inspection Canvas */}
        <div className="lg:col-span-5">
          <InspectionViewer
            result={result}
            originalImagePreview={originalImagePreview}
          />
        </div>

        {/* Right Column: Real-time Telemetry & Metrics */}
        <div className="lg:col-span-3">
          <TelemetryPanel result={result} />
        </div>
      </main>

      {/* 15-Category Benchmark Modal */}
      <BenchmarkModal
        isOpen={isBenchmarkOpen}
        onClose={() => setIsBenchmarkOpen(false)}
        benchmarks={benchmarks}
        activeCategory={activeCategory}
        onSelectCategory={(catId) => setActiveCategory(catId)}
      />

      {/* Footer */}
      <footer className="bg-slate-900 border-t border-slate-800 py-3 px-6 text-center text-xs text-slate-500">
        AIML-26 — Visual Defect Detection for Manufacturing Quality Control | MVTec AD Anomaly Inspection Engine
      </footer>
    </div>
  );
}
