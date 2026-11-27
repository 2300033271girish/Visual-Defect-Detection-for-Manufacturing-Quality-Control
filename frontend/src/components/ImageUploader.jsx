import React, { useState } from 'react';
import { UploadCloud, Image as ImageIcon, Play, Sliders, RefreshCw } from 'lucide-react';

export default function ImageUploader({ onAnalyze, loading, activeCategory }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [overrideImgThresh, setOverrideImgThresh] = useState('');
  const [overridePixThresh, setOverridePixThresh] = useState('');
  const [showAdvanced, setShowAdvanced] = useState(false);

  const handleFileChange = (file) => {
    if (!file) return;
    setSelectedFile(file);
    const reader = new FileReader();
    reader.onloadend = () => {
      setPreviewUrl(reader.result);
    };
    reader.readAsDataURL(file);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileChange(e.dataTransfer.files[0]);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!selectedFile) return;
    const imgT = overrideImgThresh !== '' ? parseFloat(overrideImgThresh) : null;
    const pixT = overridePixThresh !== '' ? parseFloat(overridePixThresh) : null;
    onAnalyze(selectedFile, imgT, pixT);
  };

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-xl">
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-sm font-semibold text-slate-200 flex items-center gap-2">
          <UploadCloud className="w-4 h-4 text-blue-400" />
          <span>Inspection Target Image</span>
        </h2>
        <button
          type="button"
          onClick={() => setShowAdvanced(!showAdvanced)}
          className="text-xs text-slate-400 hover:text-slate-200 flex items-center gap-1 bg-slate-800 px-2 py-1 rounded border border-slate-700"
        >
          <Sliders className="w-3 h-3 text-slate-400" />
          <span>{showAdvanced ? 'Hide Config' : 'Thresholds'}</span>
        </button>
      </div>

      {/* Advanced Threshold Controls */}
      {showAdvanced && (
        <div className="mb-4 p-3 bg-slate-950/80 rounded-lg border border-slate-800 grid grid-cols-2 gap-3 text-xs">
          <div>
            <label className="block text-slate-400 mb-1">Image Anomaly Threshold</label>
            <input
              type="number"
              step="0.01"
              min="0"
              max="2"
              placeholder="Default category value"
              value={overrideImgThresh}
              onChange={(e) => setOverrideImgThresh(e.target.value)}
              className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1 text-slate-200 focus:outline-none focus:border-blue-500 font-mono"
            />
          </div>
          <div>
            <label className="block text-slate-400 mb-1 font-sans">Pixel Mask Threshold</label>
            <input
              type="number"
              step="0.01"
              min="0"
              max="1"
              placeholder="Default category value"
              value={overridePixThresh}
              onChange={(e) => setOverridePixThresh(e.target.value)}
              className="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1 text-slate-200 focus:outline-none focus:border-blue-500 font-mono"
            />
          </div>
        </div>
      )}

      {/* Drag and Drop Zone */}
      <div
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        className={`relative border-2 border-dashed rounded-xl p-6 text-center transition-all flex flex-col items-center justify-center min-h-[220px] ${
          previewUrl
            ? 'border-blue-500/50 bg-slate-950/40'
            : 'border-slate-700 hover:border-slate-500 bg-slate-950/20'
        }`}
      >
        <input
          type="file"
          accept="image/*"
          id="image-file-input"
          onChange={(e) => e.target.files && handleFileChange(e.target.files[0])}
          className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
        />

        {previewUrl ? (
          <div className="relative group w-full flex flex-col items-center">
            <img
              src={previewUrl}
              alt="Inspection Preview"
              className="max-h-48 max-w-full rounded-lg object-contain border border-slate-800 shadow-md"
            />
            <p className="mt-2 text-xs text-slate-400 font-mono truncate max-w-xs">{selectedFile?.name}</p>
            <span className="text-[10px] text-blue-400 mt-0.5">Click or drag new image to replace</span>
          </div>
        ) : (
          <div className="flex flex-col items-center space-y-2">
            <div className="p-3 bg-slate-800 text-blue-400 rounded-full border border-slate-700">
              <ImageIcon className="w-8 h-8" />
            </div>
            <div>
              <p className="text-sm font-medium text-slate-300">Drop inspection image here</p>
              <p className="text-xs text-slate-500 mt-1">Supports PNG, JPG, BMP format (224x224 or high-res)</p>
            </div>
          </div>
        )}
      </div>

      {/* Analyze Trigger Button */}
      <button
        onClick={handleSubmit}
        disabled={!selectedFile || loading}
        className={`w-full mt-4 py-3 px-4 rounded-xl font-semibold text-sm flex items-center justify-center space-x-2 transition-all shadow-lg ${
          !selectedFile || loading
            ? 'bg-slate-800 text-slate-500 cursor-not-allowed border border-slate-700'
            : 'bg-blue-600 hover:bg-blue-500 text-white shadow-blue-600/30 active:scale-[0.99]'
        }`}
      >
        {loading ? (
          <>
            <RefreshCw className="w-4 h-4 animate-spin text-white" />
            <span>Processing PatchCore Inspection...</span>
          </>
        ) : (
          <>
            <Play className="w-4 h-4 fill-current" />
            <span>Analyze Image ({activeCategory.toUpperCase()})</span>
          </>
        )}
      </button>
    </div>
  );
}
