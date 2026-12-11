import React, { useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { FolderPlus, Trash2, Users } from 'lucide-react';
import { apiRequest } from '@/services/api';
import { useAuth } from '@/context/AuthContext';
import { useProjectContext } from '@/context/ProjectContext';
import { Button, Card, CardHeader, EmptyState } from '@/components/ui';

export function ProjectsPage() {
  const { user } = useAuth();
  const { projects, activeProjectId, setActiveProjectId, refreshProjects } = useProjectContext();
  const queryClient = useQueryClient();

  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [modality, setModality] = useState('X-RAY');
  const [initialPct, setInitialPct] = useState(20);
  const [classesInput, setClassesInput] = useState('Normal, Pneumonia');
  const [strategy, setStrategy] = useState('hybrid');
  const [backbone, setBackbone] = useState('resnet18');
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    setErr(null);
    setMsg(null);
    setBusy(true);
    try {
      const palette = ['#10b981', '#ef4444', '#0ea5e9', '#f59e0b', '#8b5cf6'];
      const classObjs = classesInput
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)
        .map((c, idx) => ({ name: c, color_hex: palette[idx % palette.length], description: '' }));
      const created = await apiRequest<{ id: number; name: string }>('/projects', {
        method: 'POST',
        body: JSON.stringify({
          name,
          description,
          modality,
          initial_label_percent: initialPct,
          active_strategy: strategy,
          default_backbone: backbone,
          classes: classObjs.length >= 2 ? classObjs : undefined,
        }),
      });
      setName('');
      setDescription('');
      setActiveProjectId(created.id);
      await refreshProjects();
      setMsg(`Created project "${created.name}".`);
    } catch (error) {
      setErr(error instanceof Error ? error.message : 'Failed to create project');
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async (id: number) => {
    if (!window.confirm('Delete this project and all its datasets, models, and annotations?')) return;
    await apiRequest(`/projects/${id}`, { method: 'DELETE' });
    await queryClient.invalidateQueries({ queryKey: ['projects'] });
    await refreshProjects();
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-slate-900">Medical Annotation Projects</h1>
        <p className="text-xs text-slate-500">
          Create multi-class projects with configurable initial labeling ratio, leakage-safe splits, and Active Learning acquisition rules.
        </p>
      </div>

      {msg && (
        <div className="rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-2 text-xs text-emerald-800">
          {msg}
        </div>
      )}
      {err && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-2 text-xs text-rose-700">
          {err}
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        {user?.role === 'admin' && (
          <Card className="lg:col-span-5">
            <CardHeader title="Create New Project" subtitle="Configure medical classes and initial pool ratio" />
            <form onSubmit={handleCreate} className="space-y-3.5 p-5">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Project Name</label>
                <input
                  required
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="Chest Radiograph Pneumonia Triage"
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Description</label>
                <textarea
                  rows={2}
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                  placeholder="Active learning evaluation on thoracic radiographs..."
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
                    <option value="MIXED">MIXED</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-700">
                    Initial Labeling %
                  </label>
                  <input
                    type="number"
                    min={5}
                    max={80}
                    value={initialPct}
                    onChange={(e) => setInitialPct(Number(e.target.value))}
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                  />
                </div>
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-700">AL Strategy</label>
                  <select
                    value={strategy}
                    onChange={(e) => setStrategy(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                  >
                    <option value="hybrid">Hybrid (U+D+Q)</option>
                    <option value="uncertainty">Uncertainty</option>
                    <option value="diversity">Diversity (Core-Set)</option>
                    <option value="qbc">Query-by-Committee</option>
                    <option value="random">Random Baseline</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-700">Default Backbone</label>
                  <select
                    value={backbone}
                    onChange={(e) => setBackbone(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                  >
                    <option value="resnet18">ResNet-18 (Default)</option>
                    <option value="resnet50">ResNet-50</option>
                    <option value="efficientnet_b0">EfficientNet-B0</option>
                    <option value="conv_lite">Conv-Lite (Fast CPU)</option>
                  </select>
                </div>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">
                  Target Classes (comma-separated)
                </label>
                <input
                  value={classesInput}
                  onChange={(e) => setClassesInput(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                />
                <p className="mt-1 text-[11px] text-slate-400">
                  Classes are also auto-discovered when uploading labeled folder ZIP benchmarks.
                </p>
              </div>
              <Button type="submit" disabled={busy} className="w-full">
                <FolderPlus className="h-4 w-4" />
                {busy ? 'Creating...' : 'Create Project'}
              </Button>
            </form>
          </Card>
        )}

        <div className={user?.role === 'admin' ? 'lg:col-span-7 space-y-4' : 'lg:col-span-12 space-y-4'}>
          {projects.length === 0 ? (
            <EmptyState
              title="No Projects Created"
              description="Use the form on the left to initialize your first medical imaging Active Learning project."
            />
          ) : (
            projects.map((p) => (
              <Card
                key={p.id}
                className={`p-5 transition ${
                  p.id === activeProjectId ? 'ring-2 ring-medical-500' : ''
                }`}
              >
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2">
                      <h3 className="text-base font-bold text-slate-900">{p.name}</h3>
                      <span className="rounded bg-slate-100 px-2 py-0.5 text-[10px] font-semibold uppercase text-slate-700">
                        {p.modality}
                      </span>
                      {p.id === activeProjectId && (
                        <span className="rounded bg-medical-50 px-2 py-0.5 text-[10px] font-semibold text-medical-700">
                          ACTIVE
                        </span>
                      )}
                    </div>
                    <p className="mt-1 text-xs text-slate-500">{p.description || 'No description'}</p>
                    <div className="mt-2.5 flex flex-wrap gap-1.5">
                      {p.label_classes.map((c) => (
                        <span
                          key={c.id}
                          className="inline-flex items-center gap-1 rounded-full border border-slate-200 px-2 py-0.5 text-[11px]"
                        >
                          <span
                            className="h-2 w-2 rounded-full"
                            style={{ backgroundColor: c.color_hex }}
                          />
                          {c.name}
                        </span>
                      ))}
                    </div>
                    <p className="mt-2.5 text-[11px] text-slate-500">
                      Initial Pool: <strong>{p.initial_label_percent}%</strong> · Strategy:{' '}
                      <strong className="uppercase">{p.active_strategy}</strong> · Backbone:{' '}
                      <strong>{p.default_backbone}</strong> · Batch: <strong>{p.query_batch_size}</strong>
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    <Button
                      size="sm"
                      variant={p.id === activeProjectId ? 'secondary' : 'outline'}
                      onClick={() => setActiveProjectId(p.id)}
                    >
                      {p.id === activeProjectId ? 'Selected' : 'Select'}
                    </Button>
                    {user?.role === 'admin' && (
                      <Button size="sm" variant="ghost" onClick={() => handleDelete(p.id)}>
                        <Trash2 className="h-4 w-4 text-rose-500" />
                      </Button>
                    )}
                  </div>
                </div>
              </Card>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
