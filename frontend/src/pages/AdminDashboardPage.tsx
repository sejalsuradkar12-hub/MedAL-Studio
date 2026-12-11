import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Activity,
  Brain,
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  IndianRupee,
  Layers,
  Play,
  Sparkles,
} from 'lucide-react';
import { apiRequest } from '@/services/api';
import { useProjectContext } from '@/context/ProjectContext';
import { useAuth } from '@/context/AuthContext';
import {
  Button,
  Card,
  CardHeader,
  EmptyState,
  LoadingSpinner,
  StatCard,
  StatusBadge,
} from '@/components/ui';
import type { BackgroundJob } from '@/types';

interface DashboardData {
  project_id: number;
  total_datasets: number;
  total_images: number;
  split_counts: { train_pool: number; val: number; test: number };
  doctor_annotated_images: number;
  ai_predicted_images: number;
  pending_doctor_reviews: number;
  unlabeled_images: number;
  completed_annotation_percentage: number;
  active_learning_rounds: number;
  current_model: {
    version_tag: string | null;
    backbone: string | null;
    val_accuracy: number | null;
    val_macro_f1: number | null;
    test_accuracy: number | null;
    test_macro_f1: number | null;
  };
  estimated_cost_savings_inr: number;
  estimated_cost_savings_percent: number;
  labeling_effort_reduction_percent: number;
}

export function AdminDashboardPage() {
  const { user } = useAuth();
  const { activeProject, activeProjectId } = useProjectContext();
  const queryClient = useQueryClient();
  const [actionMsg, setActionMsg] = useState<string | null>(null);
  const [actionErr, setActionErr] = useState<string | null>(null);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [seedMode, setSeedMode] = useState<'doctor' | 'benchmark_auto'>('doctor');
  const [queryMode, setQueryMode] = useState<'doctor' | 'benchmark_auto'>('doctor');

  const { data: dash, isLoading } = useQuery<DashboardData>({
    queryKey: ['project-dashboard', activeProjectId],
    queryFn: () => apiRequest<DashboardData>(`/projects/${activeProjectId}/dashboard`),
    enabled: !!activeProjectId,
    refetchInterval: 8000,
  });

  const { data: jobs = [] } = useQuery<BackgroundJob[]>({
    queryKey: ['project-jobs', activeProjectId],
    queryFn: () => apiRequest<BackgroundJob[]>(`/projects/${activeProjectId}/jobs`),
    enabled: !!activeProjectId,
    refetchInterval: 4000,
  });

  const triggerAction = async (key: string, fn: () => Promise<void>) => {
    setActionErr(null);
    setActionMsg(null);
    setBusyAction(key);
    try {
      await fn();
      await queryClient.invalidateQueries({ queryKey: ['project-dashboard', activeProjectId] });
      await queryClient.invalidateQueries({ queryKey: ['project-jobs', activeProjectId] });
    } catch (e) {
      setActionErr(e instanceof Error ? e.message : 'Action failed.');
    } finally {
      setBusyAction(null);
    }
  };

  if (!activeProject) {
    return (
      <EmptyState
        title="No Active Medical Annotation Project"
        description="Create your first Active Learning project to upload Chest X-ray, MRI, CT, or DICOM datasets."
        action={
          <Link to="/projects">
            <Button>Create Project</Button>
          </Link>
        }
      />
    );
  }

  if (isLoading || !dash) return <LoadingSpinner />;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-slate-900">{activeProject.name} — Command Center</h1>
          <p className="text-xs text-slate-500">
            Modality: <strong>{activeProject.modality}</strong> · Active Strategy:{' '}
            <strong className="uppercase">{activeProject.active_strategy}</strong> · Weights (α=
            {activeProject.weight_alpha}, β={activeProject.weight_beta}, γ=
            {activeProject.weight_gamma})
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Link to="/datasets">
            <Button variant="outline" size="sm">Upload Dataset</Button>
          </Link>
          <Link to="/review-queue">
            <Button variant="secondary" size="sm">Open Review Queue</Button>
          </Link>
        </div>
      </div>

      {actionMsg && (
        <div className="rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs text-emerald-800">
          {actionMsg}
        </div>
      )}
      {actionErr && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-700">
          {actionErr}
        </div>
      )}

      {/* Real Database KPIs */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Total Images & Datasets"
          value={dash.total_images}
          subtext={`${dash.total_datasets} datasets · Train ${dash.split_counts.train_pool} / Val ${dash.split_counts.val} / Test ${dash.split_counts.test}`}
          icon={<Database className="h-5 w-5" />}
          accent="blue"
        />
        <StatCard
          label="Doctor-Verified Annotations"
          value={`${dash.doctor_annotated_images} (${dash.completed_annotation_percentage}%)`}
          subtext={`${dash.pending_doctor_reviews} awaiting review · ${dash.ai_predicted_images} provisional AI`}
          icon={<CheckCircle2 className="h-5 w-5" />}
          accent="emerald"
        />
        <StatCard
          label="Active Model Performance"
          value={
            dash.current_model.version_tag
              ? `${dash.current_model.version_tag} (${((dash.current_model.val_macro_f1 ?? 0) * 100).toFixed(1)}% F1)`
              : 'Not Trained'
          }
          subtext={
            dash.current_model.test_accuracy != null
              ? `Test Acc: ${(dash.current_model.test_accuracy * 100).toFixed(1)}% · ${dash.active_learning_rounds} AL rounds`
              : `${dash.active_learning_rounds} Active Learning rounds`
          }
          icon={<Brain className="h-5 w-5" />}
          accent="teal"
        />
        <StatCard
          label="Estimated Cost Savings"
          value={`₹${dash.estimated_cost_savings_inr.toLocaleString('en-IN')}`}
          subtext={`${dash.estimated_cost_savings_percent}% cost reduction · ${dash.labeling_effort_reduction_percent}% fewer manual scans`}
          icon={<IndianRupee className="h-5 w-5" />}
          accent="amber"
        />
      </div>

      {/* Pool Breakdown & One-Click Iterative Actions */}
      <div className="grid gap-6 lg:grid-cols-12">
        <Card className="lg:col-span-7">
          <CardHeader
            title="Active Learning Pipeline Orchestration"
            subtitle="Execute iterative human-in-the-loop steps directly on live project data"
          />
          <div className="grid gap-3 p-5 sm:grid-cols-2">
            <div className="rounded-lg border border-slate-200 p-4">
              <p className="text-xs font-semibold text-slate-800">
                1. Select Initial {activeProject.initial_label_percent}% Seed Pool
              </p>
              <p className="mt-1 text-[11px] text-slate-500">
                Selects from eligible train pool ({dash.unlabeled_images} unlabeled). Remaining pool stays hidden.
              </p>
              {user?.role === 'admin' && (
                <>
                  <div className="mt-2.5 grid grid-cols-2 gap-1.5 text-[11px]">
                    <button
                      type="button"
                      onClick={() => setSeedMode('doctor')}
                      className={`rounded-md border px-2 py-1.5 text-left font-medium transition ${
                        seedMode === 'doctor'
                          ? 'border-medical-600 bg-sky-50 text-medical-800'
                          : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                      }`}
                    >
                      Doctor Annotation
                    </button>
                    <button
                      type="button"
                      onClick={() => setSeedMode('benchmark_auto')}
                      className={`rounded-md border px-2 py-1.5 text-left font-medium transition ${
                        seedMode === 'benchmark_auto'
                          ? 'border-teal-600 bg-teal-50 text-teal-800'
                          : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                      }`}
                    >
                      Auto-Label (20% Seed)
                    </button>
                  </div>
                  <Button
                    size="sm"
                    className="mt-2.5"
                    disabled={busyAction === 'seed' || dash.unlabeled_images === 0}
                    onClick={() =>
                      triggerAction('seed', async () => {
                        const r = await apiRequest<{ selected_count: number; round_number: number }>(
                          `/projects/${activeProject.id}/initial-pool`,
                          { method: 'POST', body: JSON.stringify({ annotation_mode: seedMode }) }
                        );
                        setActionMsg(
                          seedMode === 'benchmark_auto'
                            ? `Auto-labeled ${r.selected_count} initial seed scans in Round #${r.round_number} (remaining pool & test split remain hidden).`
                            : `Queued ${r.selected_count} initial images in Round #${r.round_number} for doctor labeling.`
                        );
                      })
                    }
                  >
                    <Sparkles className="h-3.5 w-3.5" />
                    {busyAction === 'seed'
                      ? 'Selecting...'
                      : seedMode === 'benchmark_auto'
                      ? 'Select & Auto-Label Seed'
                      : 'Select Initial Pool'}
                  </Button>
                </>
              )}
            </div>

            <div className="rounded-lg border border-slate-200 p-4">
              <p className="text-xs font-semibold text-slate-800">2. Train / Retrain Deep Model</p>
              <p className="mt-1 text-[11px] text-slate-500">
                Trains {activeProject.default_backbone} + 3-model QBC committee on {dash.doctor_annotated_images} verified scans.
              </p>
              {user?.role === 'admin' && (
                <Button
                  size="sm"
                  variant="secondary"
                  className="mt-3"
                  disabled={busyAction === 'train' || dash.doctor_annotated_images < 2}
                  onClick={() =>
                    triggerAction('train', async () => {
                      const res = await apiRequest<{ job_uuid: string }>(
                        `/projects/${activeProject.id}/train`,
                        { method: 'POST', body: JSON.stringify({ epochs: 5 }) }
                      );
                      setActionMsg(`Started background training job (${res.job_uuid.slice(0, 8)}). Watch status below.`);
                    })
                  }
                >
                  <Play className="h-3.5 w-3.5" />
                  {busyAction === 'train' ? 'Starting...' : 'Train & Predict Pool'}
                </Button>
              )}
            </div>

            <div className="rounded-lg border border-slate-200 p-4">
              <p className="text-xs font-semibold text-slate-800">
                3. Execute Active Learning Query
              </p>
              <p className="mt-1 text-[11px] text-slate-500">
                Ranks remaining pool via {activeProject.active_strategy.toUpperCase()} and selects {activeProject.query_batch_size} informative scans.
              </p>
              {user?.role === 'admin' && (
                <>
                  <div className="mt-2.5 grid grid-cols-2 gap-1.5 text-[11px]">
                    <button
                      type="button"
                      onClick={() => setQueryMode('doctor')}
                      className={`rounded-md border px-2 py-1.5 text-left font-medium transition ${
                        queryMode === 'doctor'
                          ? 'border-medical-600 bg-sky-50 text-medical-800'
                          : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                      }`}
                    >
                      Doctor Review
                    </button>
                    <button
                      type="button"
                      onClick={() => setQueryMode('benchmark_auto')}
                      className={`rounded-md border px-2 py-1.5 text-left font-medium transition ${
                        queryMode === 'benchmark_auto'
                          ? 'border-teal-600 bg-teal-50 text-teal-800'
                          : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                      }`}
                    >
                      Auto-Label Batch
                    </button>
                  </div>
                  <Button
                    size="sm"
                    className="mt-2.5"
                    disabled={busyAction === 'query' || !dash.current_model.version_tag}
                    onClick={() =>
                      triggerAction('query', async () => {
                        const r = await apiRequest<{ selected_count: number; round_number: number }>(
                          `/projects/${activeProject.id}/active-learning/query`,
                          { method: 'POST', body: JSON.stringify({ annotation_mode: queryMode }) }
                        );
                        setActionMsg(
                          queryMode === 'benchmark_auto'
                            ? `Active Learning Round #${r.round_number} auto-labeled ${r.selected_count} queried scans (remaining pool hidden).`
                            : `Active Learning Round #${r.round_number} queued ${r.selected_count} scans with Grad-CAM heatmaps.`
                        );
                      })
                    }
                  >
                    <Layers className="h-3.5 w-3.5" />
                    {busyAction === 'query' ? 'Scoring Pool...' : 'Query Next Batch'}
                  </Button>
                </>
              )}
            </div>

            <div className="rounded-lg border border-slate-200 p-4">
              <p className="text-xs font-semibold text-slate-800">4. Doctor Review & Verification</p>
              <p className="mt-1 text-[11px] text-slate-500">
                {dash.pending_doctor_reviews} scans currently waiting in the prioritized review queue.
              </p>
              <div className="mt-3 flex flex-wrap gap-2">
                <Link to="/annotate">
                  <Button size="sm" variant="outline">
                    Open Annotation Workspace
                  </Button>
                </Link>
                {user?.role === 'admin' && dash.pending_doctor_reviews > 0 && (
                  <Button
                    size="sm"
                    variant="secondary"
                    disabled={busyAction === 'autolabel_queue'}
                    onClick={() =>
                      triggerAction('autolabel_queue', async () => {
                        const res = await apiRequest<{ labeled_count: number }>(
                          `/projects/${activeProject.id}/queue/auto-label-benchmark`,
                          { method: 'POST' }
                        );
                        setActionMsg(
                          `Auto-labeled ${res.labeled_count} queued scan(s) using benchmark labels (remaining pool stays hidden).`
                        );
                      })
                    }
                  >
                    <Sparkles className="h-3.5 w-3.5" />
                    {busyAction === 'autolabel_queue' ? 'Labeling...' : 'Auto-Label Queue (Benchmark)'}
                  </Button>
                )}
              </div>
            </div>
          </div>
        </Card>

        <Card className="lg:col-span-5">
          <CardHeader
            title="Background Workers & Jobs"
            subtitle="Live execution progress for training and benchmark jobs"
          />
          <div className="divide-y divide-slate-100 p-4">
            {jobs.length === 0 ? (
              <p className="py-6 text-center text-xs text-slate-500">
                No background training or experiment jobs recorded yet.
              </p>
            ) : (
              jobs.slice(0, 6).map((job) => (
                <div key={job.job_uuid} className="py-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-slate-800">
                      {job.job_type.replace(/_/g, ' ')}
                    </span>
                    <StatusBadge status={job.status} />
                  </div>
                  <p className="mt-0.5 text-[11px] text-slate-500">{job.current_step}</p>
                  <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
                    <div
                      className={`h-full transition-all ${
                        job.status === 'failed'
                          ? 'bg-rose-500'
                          : job.status === 'completed'
                          ? 'bg-emerald-500'
                          : 'bg-medical-500'
                      }`}
                      style={{ width: `${job.progress_percent}%` }}
                    />
                  </div>
                  {job.error_message && (
                    <p className="mt-1 text-[11px] text-rose-600">{job.error_message}</p>
                  )}
                </div>
              ))
            )}
          </div>
        </Card>
      </div>
    </div>
  );
}
