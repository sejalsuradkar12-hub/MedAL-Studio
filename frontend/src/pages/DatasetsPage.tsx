import React, { useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Database, FileArchive, ShieldCheck, Sparkles, Trash2, UploadCloud } from 'lucide-react';
import { apiRequest } from '@/services/api';
import { useProjectContext } from '@/context/ProjectContext';
import { useAuth } from '@/context/AuthContext';
import { Button, Card, CardHeader, EmptyState, LoadingSpinner, StatusBadge } from '@/components/ui';
import type { Dataset } from '@/types';

interface DatasetStats {
  dataset_id: number;
  total_images: number;
  split_counts: Record<string, number>;
  status_counts: Record<string, number>;
  verified_class_distribution: Record<string, number>;
  avg_dimensions: { width: number; height: number };
}

export function DatasetsPage() {
  const { user } = useAuth();
  const { activeProject, activeProjectId, refreshProjects } = useProjectContext();
  const queryClient = useQueryClient();

  const [datasetName, setDatasetName] = useState('');
  const [description, setDescription] = useState('');
  const [modality, setModality] = useState('X-RAY');
  const [preprocessSize, setPreprocessSize] = useState(128);
  const [files, setFiles] = useState<FileList | null>(null);
  const [selectedDsId, setSelectedDsId] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const { data: datasets = [], isLoading } = useQuery<Dataset[]>({
    queryKey: ['datasets', activeProjectId],
    queryFn: () => apiRequest<Dataset[]>(`/projects/${activeProjectId}/datasets`),
    enabled: !!activeProjectId,
  });

  const activeDsId = selectedDsId || datasets[0]?.id || null;

  const { data: stats } = useQuery<DatasetStats>({
    queryKey: ['dataset-stats', activeDsId],
    queryFn: () => apiRequest<DatasetStats>(`/datasets/${activeDsId}/stats`),
    enabled: !!activeDsId,
  });

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeProjectId || !files || files.length === 0) return;
    setBusy(true);
    setErr(null);
    setMsg(null);
    try {
      const fd = new FormData();
      fd.append('name', datasetName || `Batch Upload (${files.length} files)`);
      fd.append('description', description);
      fd.append('modality', modality);
      fd.append('preprocess_size', String(preprocessSize));
      fd.append('auto_discover_classes', 'true');
      Array.from(files).forEach((f) => fd.append('files', f));

      const ds = await apiRequest<Dataset>(`/projects/${activeProjectId}/datasets/upload`, {
        method: 'POST',
        body: fd,
      });
      setDatasetName('');
      setDescription('');
      setFiles(null);
      setSelectedDsId(ds.id);
      await queryClient.invalidateQueries({ queryKey: ['datasets', activeProjectId] });
      await refreshProjects();
      setMsg(
        `Uploaded "${ds.name}": ${ds.accepted_images} images ingested, ${ds.duplicate_count} duplicates skipped, ${ds.invalid_count} invalid files ignored.`
      );
    } catch (error) {
      setErr(error instanceof Error ? error.message : 'Upload failed');
    } finally {
      setBusy(false);
    }
  };

  const handleLoadSample = async (preset: 'chest_xray_sample' | 'ct_organ_sample') => {
    if (!activeProjectId) return;
    setBusy(true);
    setErr(null);
    setMsg(null);
    try {
      const ds = await apiRequest<Dataset>(
        `/projects/${activeProjectId}/datasets/load-sample?preset=${preset}`,
        { method: 'POST' }
      );
      setSelectedDsId(ds.id);
      await queryClient.invalidateQueries({ queryKey: ['datasets', activeProjectId] });
      await refreshProjects();
      setMsg(`Loaded open-licensed sample "${ds.name}" (${ds.accepted_images} scans).`);
    } catch (error) {
      setErr(error instanceof Error ? error.message : 'Sample load failed');
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async (id: number) => {
    if (!window.confirm('Delete this dataset and all its stored image records?')) return;
    await apiRequest(`/datasets/${id}`, { method: 'DELETE' });
    await queryClient.invalidateQueries({ queryKey: ['datasets', activeProjectId] });
  };

  if (!activeProject) {
    return (
      <EmptyState
        title="Select or Create a Project First"
        description="Datasets belong to a medical annotation project."
      />
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Dataset Management & Splits</h1>
          <p className="text-xs text-slate-500">
            Supports PNG, JPG, JPEG, ZIP archives with folder labels or manifest.csv, and DICOM (.dcm) with automatic PHI de-identification and SHA-256 + perceptual deduplication.
          </p>
        </div>
      </div>

      <div className="flex items-start gap-2.5 rounded-xl border border-sky-200 bg-sky-50 px-4 py-3 text-xs text-sky-900">
        <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-sky-600" />
        <span>
          <strong>Leakage-Safe Partitioning Policy:</strong> Uploaded datasets are automatically partitioned (at patient level when patient IDs exist) into <strong>Train Pool</strong>, <strong>Validation</strong>, and <strong>Untouched Test</strong> sets. The initial {activeProject.initial_label_percent}% seed and all Active Learning queries are sampled strictly from the eligible <strong>Train Pool</strong>, never from the held-out Test set.
        </span>
      </div>

      {msg && (
        <div className="rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs text-emerald-800">
          {msg}
        </div>
      )}
      {err && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-700">
          {err}
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        {user?.role === 'admin' && (
          <Card className="lg:col-span-5">
            <CardHeader
              title="Upload Medical Images / ZIP / DICOM"
              subtitle="Drag & drop images or a ZIP benchmark archive"
            />
            <div className="space-y-5 p-5">
              <form onSubmit={handleUpload} className="space-y-3.5">
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-700">Dataset Name</label>
                  <input
                    required
                    value={datasetName}
                    onChange={(e) => setDatasetName(e.target.value)}
                    placeholder="Hospital Cohort Thoracic X-Rays"
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                  />
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-700">Modality</label>
                    <select
                      value={modality}
                      onChange={(e) => setModality(e.target.value)}
                      className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                    >
                      <option value="X-RAY">X-RAY</option>
                      <option value="MRI">MRI</option>
                      <option value="CT">CT</option>
                      <option value="HISTOPATHOLOGY">HISTOPATHOLOGY</option>
                    </select>
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-700">
                      Preprocess Size (px)
                    </label>
                    <select
                      value={preprocessSize}
                      onChange={(e) => setPreprocessSize(Number(e.target.value))}
                      className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                    >
                      <option value={128}>128 × 128</option>
                      <option value={224}>224 × 224</option>
                      <option value={256}>256 × 256</option>
                    </select>
                  </div>
                </div>
                <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-300 bg-slate-50 p-6 text-center hover:border-medical-500 hover:bg-medical-50/40">
                  <UploadCloud className="mb-2 h-7 w-7 text-medical-600" />
                  <span className="text-xs font-semibold text-slate-700">
                    {files && files.length > 0
                      ? `${files.length} file(s) selected`
                      : 'Click or drag PNG, JPG, DICOM, or ZIP files here'}
                  </span>
                  <input
                    type="file"
                    multiple
                    accept=".png,.jpg,.jpeg,.bmp,.tif,.tiff,.dcm,.dicom,.zip,.csv"
                    className="hidden"
                    onChange={(e) => setFiles(e.target.files)}
                  />
                </label>
                <Button type="submit" disabled={busy || !files?.length} className="w-full">
                  <FileArchive className="h-4 w-4" />
                  {busy ? 'Preprocessing & Splitting...' : 'Upload & Preprocess Dataset'}
                </Button>
              </form>

              <div className="border-t border-slate-100 pt-4">
                <p className="mb-2 text-xs font-semibold text-slate-700">
                  Load Bundled Open-Licensed Medical Benchmarks
                </p>
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    disabled={busy}
                    onClick={() => handleLoadSample('chest_xray_sample')}
                  >
                    <Sparkles className="h-3.5 w-3.5 text-medical-600" />
                    Chest X-Ray (110)
                  </Button>
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    disabled={busy}
                    onClick={() => handleLoadSample('ct_organ_sample')}
                  >
                    <Sparkles className="h-3.5 w-3.5 text-teal-600" />
                    Multi-Organ CT (105)
                  </Button>
                </div>
              </div>
            </div>
          </Card>
        )}

        <div className={user?.role === 'admin' ? 'lg:col-span-7 space-y-6' : 'lg:col-span-12 space-y-6'}>
          <Card>
            <CardHeader title="Project Datasets" subtitle={`${datasets.length} dataset batch(es)`} />
            <div className="p-4">
              {isLoading ? (
                <LoadingSpinner />
              ) : datasets.length === 0 ? (
                <EmptyState
                  title="No Datasets Uploaded"
                  description="Upload medical scans or load one of the bundled open-licensed Chest X-Ray / CT sample archives."
                />
              ) : (
                <div className="divide-y divide-slate-100">
                  {datasets.map((ds) => (
                    <div
                      key={ds.id}
                      onClick={() => setSelectedDsId(ds.id)}
                      className={`flex cursor-pointer flex-wrap items-center justify-between gap-3 rounded-lg p-3 transition ${
                        ds.id === activeDsId ? 'bg-medical-50/70' : 'hover:bg-slate-50'
                      }`}
                    >
                      <div>
                        <div className="flex items-center gap-2">
                          <Database className="h-4 w-4 text-medical-600" />
                          <span className="text-sm font-semibold text-slate-900">{ds.name}</span>
                          <StatusBadge status={ds.status} />
                        </div>
                        <p className="mt-1 text-xs text-slate-500">
                          Accepted: <strong>{ds.accepted_images}</strong> · Duplicates skipped:{' '}
                          <strong>{ds.duplicate_count}</strong> · Invalid:{' '}
                          <strong>{ds.invalid_count}</strong> · Size: {ds.preprocess_size}px
                        </p>
                      </div>
                      {user?.role === 'admin' && (
                        <Button
                          size="sm"
                          variant="ghost"
                          onClick={(e) => {
                            e.stopPropagation();
                            handleDelete(ds.id);
                          }}
                        >
                          <Trash2 className="h-4 w-4 text-rose-500" />
                        </Button>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </Card>

          {stats && (
            <Card>
              <CardHeader
                title="Dataset Validation & Partition Telemetry"
                subtitle={`Dataset #${stats.dataset_id} · Avg original resolution ${stats.avg_dimensions.width} × ${stats.avg_dimensions.height} px`}
              />
              <div className="grid gap-4 p-5 sm:grid-cols-3">
                <div className="rounded-lg border border-slate-200 p-3">
                  <p className="text-[11px] font-semibold uppercase text-slate-500">Leakage-Safe Splits</p>
                  <div className="mt-2 space-y-1 text-xs">
                    {Object.entries(stats.split_counts).map(([k, v]) => (
                      <div key={k} className="flex justify-between">
                        <span className="text-slate-600">{k}</span>
                        <span className="font-mono font-semibold">{v}</span>
                      </div>
                    ))}
                  </div>
                </div>
                <div className="rounded-lg border border-slate-200 p-3">
                  <p className="text-[11px] font-semibold uppercase text-slate-500">Verification Status</p>
                  <div className="mt-2 space-y-1 text-xs">
                    {Object.entries(stats.status_counts).map(([k, v]) => (
                      <div key={k} className="flex justify-between">
                        <span className="text-slate-600">{k}</span>
                        <span className="font-mono font-semibold">{v}</span>
                      </div>
                    ))}
                  </div>
                </div>
                <div className="rounded-lg border border-slate-200 p-3">
                  <p className="text-[11px] font-semibold uppercase text-slate-500">Doctor-Verified Classes</p>
                  <div className="mt-2 space-y-1 text-xs">
                    {Object.keys(stats.verified_class_distribution).length === 0 ? (
                      <span className="text-slate-400">No verified labels yet</span>
                    ) : (
                      Object.entries(stats.verified_class_distribution).map(([k, v]) => (
                        <div key={k} className="flex justify-between">
                          <span className="text-slate-600">{k}</span>
                          <span className="font-mono font-semibold">{v}</span>
                        </div>
                      ))
                    )}
                  </div>
                </div>
              </div>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
