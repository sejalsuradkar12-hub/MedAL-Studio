import React, { useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Brain, Play } from 'lucide-react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { apiRequest } from '@/services/api';
import { useProjectContext } from '@/context/ProjectContext';
import { Button, Card, CardHeader, EmptyState, LoadingSpinner, StatusBadge } from '@/components/ui';
import type { BackgroundJob, TrainingRun } from '@/types';

export function ModelTrainingPage() {
  const { activeProject, activeProjectId } = useProjectContext();
  const queryClient = useQueryClient();

  const [backbone, setBackbone] = useState('resnet18');
  const [epochs, setEpochs] = useState(6);
  const [batchSize, setBatchSize] = useState(16);
  const [lr, setLr] = useState(0.0003);
  const [imageSize, setImageSize] = useState(128);
  const [classWeights, setClassWeights] = useState(true);
  const [trainCommittee, setTrainCommittee] = useState(true);
  const [mcPasses, setMcPasses] = useState(0);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const { data: runs = [], isLoading } = useQuery<TrainingRun[]>({
    queryKey: ['training-runs', activeProjectId],
    queryFn: () => apiRequest(`/projects/${activeProjectId}/training-runs`),
    enabled: !!activeProjectId,
    refetchInterval: 3000,
  });

  const { data: jobs = [] } = useQuery<BackgroundJob[]>({
    queryKey: ['project-jobs', activeProjectId],
    queryFn: () => apiRequest(`/projects/${activeProjectId}/jobs`),
    enabled: !!activeProjectId,
    refetchInterval: 3000,
  });

  if (!activeProject) {
    return <EmptyState title="No Active Project" description="Select a project to configure PyTorch training." />;
  }

  const startTraining = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setErr(null);
    setMsg(null);
    try {
      const res = await apiRequest<{ training_run_id: number; job_uuid: string }>(
        `/projects/${activeProject.id}/train`,
        {
          method: 'POST',
          body: JSON.stringify({
            backbone,
            epochs,
            batch_size: batchSize,
            learning_rate: lr,
            image_size: imageSize,
            use_class_weights: classWeights,
            train_committee: trainCommittee,
            run_inference_after: true,
            mc_dropout_passes: mcPasses,
          }),
        }
      );
      setMsg(`Training job #${res.training_run_id} dispatched (worker ${res.job_uuid.slice(0, 8)}).`);
      await queryClient.invalidateQueries({ queryKey: ['training-runs', activeProjectId] });
      await queryClient.invalidateQueries({ queryKey: ['project-jobs', activeProjectId] });
    } catch (error) {
      setErr(error instanceof Error ? error.message : 'Failed to start training');
    } finally {
      setBusy(false);
    }
  };

  const latestRun = runs[0];
  const epochChart =
    latestRun?.history_json?.train_losses?.map((tl, idx) => ({
      epoch: idx + 1,
      train_loss: tl,
      val_loss: latestRun.history_json.val_losses?.[idx] ?? null,
      val_accuracy: latestRun.history_json.val_accuracies?.[idx] ?? null,
    })) || [];

  const activeTrainJob = jobs.find(
    (j) => j.job_type === 'model_training' && (j.status === 'pending' || j.status === 'running')
  );

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-slate-900">AI Model Training Pipeline</h1>
        <p className="text-xs text-slate-500">
          Train transfer-learning CNNs (ResNet18/50, EfficientNet-B0, Conv-Lite) + QBC committee using doctor-verified train_pool annotations.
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

      {activeTrainJob && (
        <Card className="border-sky-200 bg-sky-50/70 p-4">
          <div className="flex items-center justify-between text-xs font-semibold text-sky-900">
            <span>Live Worker Progress: {activeTrainJob.current_step}</span>
            <span>{activeTrainJob.progress_percent}%</span>
          </div>
          <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-sky-100">
            <div
              className="h-full bg-medical-600 transition-all"
              style={{ width: `${activeTrainJob.progress_percent}%` }}
            />
          </div>
        </Card>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        <Card className="lg:col-span-5">
          <CardHeader title="Training Configuration" subtitle="Uses GPU if available, otherwise CPU" />
          <form onSubmit={startTraining} className="space-y-3.5 p-5 text-xs">
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block font-medium text-slate-700">Backbone Architecture</label>
                <select
                  aria-label="Backbone Architecture"
                  value={backbone}
                  onChange={(e) => setBackbone(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                >
                  <option value="resnet18">ResNet-18 (Recommended)</option>
                  <option value="resnet50">ResNet-50</option>
                  <option value="efficientnet_b0">EfficientNet-B0</option>
                  <option value="conv_lite">Conv-Lite (Ultra-fast CPU)</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block font-medium text-slate-700">Epochs</label>
                <input
                  type="number"
                  min={1}
                  max={100}
                  value={epochs}
                  onChange={(e) => setEpochs(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                />
              </div>
            </div>
            <div className="grid grid-cols-3 gap-3">
              <div>
                <label className="mb-1 block font-medium text-slate-700">Batch Size</label>
                <input
                  type="number"
                  min={2}
                  max={128}
                  value={batchSize}
                  onChange={(e) => setBatchSize(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-2 text-sm"
                />
              </div>
              <div>
                <label className="mb-1 block font-medium text-slate-700">Learning Rate</label>
                <input
                  type="number"
                  step="0.0001"
                  value={lr}
                  onChange={(e) => setLr(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-2 text-sm"
                />
              </div>
              <div>
                <label className="mb-1 block font-medium text-slate-700">Image Size</label>
                <select
                  value={imageSize}
                  onChange={(e) => setImageSize(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-2 text-sm"
                >
                  <option value={64}>64</option>
                  <option value={128}>128</option>
                  <option value={224}>224</option>
                </select>
              </div>
            </div>

            <div className="space-y-2 rounded-lg bg-slate-50 p-3">
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={classWeights}
                  onChange={(e) => setClassWeights(e.target.checked)}
                />
                <span>Class-Imbalance Weighted Cross-Entropy Loss</span>
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={trainCommittee}
                  onChange={(e) => setTrainCommittee(e.target.checked)}
                />
                <span>Train 3-Model Diverse QBC Committee Ensemble</span>
              </label>
              <div className="flex items-center justify-between pt-1">
                <span>MC Dropout Passes (0 = off)</span>
                <input
                  type="number"
                  min={0}
                  max={20}
                  value={mcPasses}
                  onChange={(e) => setMcPasses(Number(e.target.value))}
                  className="w-20 rounded border border-slate-300 px-2 py-1 text-right"
                />
              </div>
            </div>

            <Button type="submit" disabled={busy} className="w-full">
              <Play className="h-4 w-4" />
              {busy ? 'Starting Training...' : 'Start Model Training & Pool Inference'}
            </Button>
          </form>
        </Card>

        <div className="space-y-6 lg:col-span-7">
          <Card>
            <CardHeader
              title="Latest Training Convergence Curve"
              subtitle={
                latestRun
                  ? `Run #${latestRun.id} (${latestRun.backbone}) · Device: ${latestRun.device_used} · Duration: ${latestRun.duration_seconds}s`
                  : 'Train a model to inspect real epoch loss & validation accuracy'
              }
            />
            <div className="h-64 p-4">
              {epochChart.length === 0 ? (
                <div className="flex h-full items-center justify-center text-xs text-slate-400">
                  No completed training run metrics yet.
                </div>
              ) : (
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={epochChart}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend />
                    <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#0284c7" strokeWidth={2} />
                    <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#f59e0b" strokeWidth={2} />
                    <Line type="monotone" dataKey="val_accuracy" name="Val Accuracy" stroke="#10b981" strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              )}
            </div>
          </Card>

          <Card>
            <CardHeader title="Training Run Logs & History" />
            <div className="divide-y divide-slate-100 p-4 text-xs">
              {isLoading ? (
                <LoadingSpinner />
              ) : runs.length === 0 ? (
                <p className="py-4 text-center text-slate-400">No training runs yet.</p>
              ) : (
                runs.map((r) => (
                  <div key={r.id} className="py-2.5">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-slate-900">
                        Run #{r.id} · {r.backbone} ({r.epochs_completed}/{r.epochs} epochs)
                      </span>
                      <StatusBadge status={r.status} />
                    </div>
                    {r.error_message && <p className="mt-1 text-rose-600">{r.error_message}</p>}
                    {r.logs_text && (
                      <pre className="mt-2 max-h-28 overflow-auto rounded bg-navy-950 p-2 font-mono text-[10px] text-sky-200">
                        {r.logs_text}
                      </pre>
                    )}
                  </div>
                ))
              )}
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}
