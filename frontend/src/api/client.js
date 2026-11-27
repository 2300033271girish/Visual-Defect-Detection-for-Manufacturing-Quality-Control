// Configurable API Base URL supporting local backend or Google Colab tunnel URL
const RAW_URL = import.meta.env.VITE_API_BASE_URL || '';
const BASE_URL = RAW_URL ? RAW_URL.replace(/\/+$/, '') : '/api';

export async function fetchHealth() {
  const res = await fetch(`${BASE_URL}/health`);
  if (!res.ok) throw new Error('Failed to fetch backend health status');
  return res.json();
}

export async function fetchCategories() {
  const res = await fetch(`${BASE_URL}/categories`);
  if (!res.ok) throw new Error('Failed to fetch product categories');
  return res.json();
}

export async function fetchBenchmarks() {
  const res = await fetch(`${BASE_URL}/benchmarks`);
  if (!res.ok) throw new Error('Failed to fetch MVTec AD benchmark evaluation');
  return res.json();
}

export async function fetchMetrics() {
  const res = await fetch(`${BASE_URL}/metrics`);
  if (!res.ok) throw new Error('Failed to fetch metrics summary');
  return res.json();
}

export async function postPrediction(file, category, imageThreshold = null, pixelThreshold = null) {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('category', category);
  if (imageThreshold !== null && imageThreshold !== undefined) {
    formData.append('image_threshold', imageThreshold);
  }
  if (pixelThreshold !== null && pixelThreshold !== undefined) {
    formData.append('pixel_threshold', pixelThreshold);
  }

  const res = await fetch(`${BASE_URL}/predict`, {
    method: 'POST',
    body: formData,
  });

  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.detail || 'Prediction request failed');
  }
  return data;
}
