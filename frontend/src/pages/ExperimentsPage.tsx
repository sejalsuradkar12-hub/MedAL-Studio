import React, { useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { GitCompare, Play } from 'lucide-react';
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
import { useAuth } from '@/context/AuthContext';
import { useProjectContext } from '@/context/ProjectContext';
import { Button, Card, CardHeader, EmptyState, LoadingSpinner, StatusBadge } from '@/components/ui';
import type { BackgroundJob, Experiment } from '@/types';

const LINE_COLORS = ['#64748b', '#0284c7', '#14b8a6', '#8b5cf6', '#f59e0b'];

export function ExperimentsPage() {
  const { user } = useAuth();
  const { activeProject, activeProjectId } = useProjectContext();
  const queryClient = useQueryClient();

  const [name, setName] = useState('Strategy Comparison Benchmark');
  const [expType, setExpType] = useState<'strategy_comparison' | 'ablation_study'>('strategy_comparison');
  const [initFrac, setInitFrac] = useState(0.2);
  const [rounds, setRounds] = useState(3);
  const [budget, setBudget] = useState(8);
  const [backbone, setBackbone] = useState<'conv_lite' | 'resnet18'>('conv_lite');
  const [epochs, setEpochs] = useState(4);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const { data: experiments = [], isLoading } = useQuery<Experiment[]>({
    queryKey: ['experiments', activeProjectId],
    queryFn: () => apiRequest<Experiment[]>(`/projects/${activeProjectId}/experiments`),
    enabled: !!activeProjectId,
    refetchInterval: 4000,
  });

  const { data: jobs = [] } = useQuery<BackgroundJob[]>({
    queryKey: ['project-jobs', activeProjectId],
    queryFn: () => apiRequest<BackgroundJob[]>(`/projects/${activeProjectId}/jobs`),
    enabled: !!activeProjectId,
    refetchInterval: 3000,
  });

  if (!activeProject) {
    return <EmptyState title="No Active Project" description="Select a project to run comparative experiments." />;
  }

  const startExperiment = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setErr(null);
    setMsg(null);
    try {
      const res = await apiRequest<{ experiment_id: number; job_uuid: string }>(
        `/projects/${activeProject.id}/experiments`,
        {
          method: 'POST',
          body: JSON.stringify({
            name,
            experiment_type: expType,
            initial_fraction: initFrac,
            rounds,
            query_budget: budget,
            backbone,
            epochs,
          }),
        }
      );
      setMsg(`Started benchmark #${res.experiment_id} (worker ${res.job_uuid.slice(0, 8)}).`);
      await queryClient.invalidateQueries({ queryKey: ['experiments', activeProjectId] });
      await queryClient.invalidateQueries({ queryKey: ['project-jobs', activeProjectId] });
    } catch (error) {
      setErr(error instanceof Error ? error.message : 'Failed to launch experiment');
    } finally {
      setBusy(false);
    }
  };

  const latestExp = experiments.find((e) => e.results.length > 0) || experiments[0];
  // Build unified Recharts curve array keyed by round
  const chartData: Array<Record<string, number | string>> = [];
  if (latestExp && latestExp.results.length > 0) {
    const numRounds = latestExp.results[0].curve_json.length;
    for (let r = 0; r < numRounds; r++) {
      const pt: Record<string, number | string> = {
        labeled_pct: `${latestExp.results[0].curve_json[r]?.labeled_percent ?? r}%`,
        round: `Round ${r}`,
      };
      latestExp.results.forEach((res) => {
        pt[res.strategy_label] = res.curve_json[r]?.macro_f1 ?? 0;
      });
      chartData.push(pt);
    }
  }

  const runningExpJob = jobs.find(
    (j) => j.job_type === 'benchmark_experiment' && (j.status === 'pending' || j.status === 'running')
  );

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-slate-900">Sampling Strategy Comparison & Ablation Studies</h1>
        <p className="text-xs text-slate-500">
          Reproducibly evaluate Random, Uncertainty, Diversity, QBC, Hybrid, and Ablation variants using the identical initial subset, split, and training protocol.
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

      {runningExpJob && (
        <Card className="border-sky-200 bg-sky-50/70 p-4">
          <div className="flex justify-between text-xs font-semibold text-sky-900">
            <span>{runningExpJob.current_step}</span>
            <span>{runningExpJob.progress_percent}%</span>
          </div>
          <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-sky-100">
            <div className="h-full bg-medical-600 transition-all" style={{ width: `${runningExpJob.progress_percent}%` }} />
          </div>
        </Card>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        {user?.role === 'admin' && (
          <Card className="lg:col-span-4">
            <CardHeader title="Run Comparative Experiment" />
            <form onSubmit={startExperiment} className="space-y-3.5 p-5 text-xs">
              <div>
                <label className="mb-1 block font-medium text-slate-700">Experiment Name</label>
                <input
                  required
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                />
              </div>
              <div>
                <label className="mb-1 block font-medium text-slate-700">Benchmark Suite</label>
                <select
                  value={expType}
                  onChange={(e) =>
                    setExpType(e.target.value as 'strategy_comparison' | 'ablation_study')
                  }
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                >
                  <option value="strategy_comparison">
                    5-Strategy Comparison (Random vs U vs D vs QBC vs Hybrid)
                  </option>
                  <option value="ablation_study">
                    Hybrid Ablation Study (Full vs w/o U vs w/o D vs w/o QBC)
                  </option>
                </select>
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="mb-1 block font-medium text-slate-700">Initial Fraction</label>
                  <input
                    type="number"
                    step="0.05"
                    min={0.05}
                    max={0.5}
                    value={initFrac}
                    onChange={(e) => setInitFrac(Number(e.target.value))}
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-2 text-sm"
                  />
                </div>
                <div>
                  <label className="mb-1 block font-medium text-slate-700">AL Rounds</label>
                  <input
                    type="number"
                    min={1}
                    max={8}
                    value={rounds}
                    onChange={(e) => setRounds(Number(e.target.value))}
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-2 text-sm"
                  />
                </div>
              </div>
              <div className="grid grid-cols-3 gap-2">
                <div>
                  <label className="mb-1 block font-medium text-slate-700">Budget/Rd</label>
                  <input
                    type="number"
                    min={2}
                    max={100}
                    value={budget}
                    onChange={(e) => setBudget(Number(e.target.value))}
                    className="w-full rounded-lg border border-slate-300 px-2 py-2 text-sm"
                  />
                </div>
                <div>
                  <label className="mb-1 block font-medium text-slate-700">Epochs</label>
                  <input
                    type="number"
                    min={2}
                    max={20}
                    value={epochs}
                    onChange={(e) => setEpochs(Number(e.target.value))}
                    className="w-full rounded-lg border border-slate-300 px-2 py-2 text-sm"
                  />
                </div>
                <div>
                  <label className="mb-1 block font-medium text-slate-700">Backbone</label>
                  <select
                    value={backbone}
                    onChange={(e) => setBackbone(e.target.value as 'conv_lite' | 'resnet18')}
                    className="w-full rounded-lg border border-slate-300 px-2 py-2 text-sm"
                  >
                    <option value="conv_lite">Conv-Lite</option>
                    <option value="resnet18">ResNet-18</option>
                  </select>
                </div>
              </div>
              <Button type="submit" disabled={busy} className="w-full">
                <Play className="h-4 w-4" />
                {busy ? 'Launching...' : 'Execute Benchmark Suite'}
              </Button>
            </form>
          </Card>
        )}

        <div className={user?.role === 'admin' ? 'lg:col-span-8 space-y-6' : 'lg:col-span-12 space-y-6'}>
          {isLoading ? (
            <LoadingSpinner />
          ) : !latestExp ? (
            <EmptyState
              title="No Comparative Experiments Run Yet"
              description="Run a benchmark suite on a labeled benchmark dataset (e.g., Chest X-Ray Sample) to inspect real Macro F1 vs Annotation Budget curves."
            />
          ) : (
            <>
              <Card>
                <CardHeader
                  title={`${latestExp.name} — Macro F1 Learning Curve`}
                  subtitle={`${latestExp.experiment_type.replace(/_/g, ' ')} · Backbone: ${latestExp.backbone}`}
                  action={<StatusBadge status={latestExp.status} />}
                />
                <div className="h-72 p-4">
                  {chartData.length === 0 ? (
                    <div className="flex h-full items-center justify-center text-xs text-slate-400">
                      Benchmark in progress...
                    </div>
                  ) : (
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={chartData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis dataKey="labeled_pct" tick={{ fontSize: 11 }} />
                        <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                        <Tooltip />
                        <Legend />
                        {latestExp.results.map((res, idx) => (
                          <Line
                            key={res.id}
                            type="monotone"
                            dataKey={res.strategy_label}
                            stroke={LINE_COLORS[idx % LINE_COLORS.length]}
                            strokeWidth={2}
                          />
                        ))}
                      </LineChart>
                    </ResponsiveContainer>
                  )}
                </div>
              </Card>

              <Card className="overflow-hidden">
                <CardHeader title="Final Strategy Evaluation Summary" />
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-slate-200 bg-slate-50 text-[11px] uppercase text-slate-500">
                      <tr>
                        <th className="px-4 py-2.5">Strategy</th>
                        <th className="px-4 py-2.5">Weights (α / β / γ)</th>
                        <th className="px-4 py-2.5">Final Test Acc</th>
                        <th className="px-4 py-2.5">Final Macro F1</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {latestExp.results.map((r) => (
                        <tr key={r.id}>
                          <td className="px-4 py-2.5 font-semibold text-slate-900">{r.strategy_label}</td>
                          <td className="px-4 py-2.5 font-mono">
                            {r.alpha} / {r.beta} / {r.gamma}
                          </td>
                          <td className="px-4 py-2.5 font-mono">{(r.final_accuracy * 100).toFixed(2)}%</td>
                          <td className="px-4 py-2.5 font-mono font-bold text-teal-700">
                            {(r.final_macro_f1 * 100).toFixed(2)}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Card>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
