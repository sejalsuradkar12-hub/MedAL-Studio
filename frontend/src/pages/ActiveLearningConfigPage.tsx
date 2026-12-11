import React, { useEffect, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { GitBranch, Layers, Play, Save, Sliders, Sparkles } from 'lucide-react';
import { apiRequest } from '@/services/api';
import { useProjectContext } from '@/context/ProjectContext';
import { Button, Card, CardHeader, EmptyState, StatusBadge } from '@/components/ui';
import type { ActiveLearningRound } from '@/types';

export function ActiveLearningConfigPage() {
  const { activeProject, activeProjectId, refreshProjects } = useProjectContext();
  const queryClient = useQueryClient();

  const [strategy, setStrategy] = useState('hybrid');
  const [uMethod, setUMethod] = useState('entropy');
  const [dMetric, setDMetric] = useState('euclidean');
  const [qMethod, setQMethod] = useState('kl_divergence');
  const [alpha, setAlpha] = useState(0.4);
  const [beta, setBeta] = useState(0.3);
  const [gamma, setGamma] = useState(0.3);
  const [adaptive, setAdaptive] = useState(false);
  const [batchSize, setBatchSize] = useState(20);
  const [budget, setBudget] = useState(200);
  const [initPct, setInitPct] = useState(20);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!activeProject) return;
    setStrategy(activeProject.active_strategy);
    setUMethod(activeProject.uncertainty_method);
    setDMetric(activeProject.diversity_metric);
    setQMethod(activeProject.qbc_method);
    setAlpha(activeProject.weight_alpha);
    setBeta(activeProject.weight_beta);
    setGamma(activeProject.weight_gamma);
    setAdaptive(activeProject.adaptive_weights_enabled);
    setBatchSize(activeProject.query_batch_size);
    setBudget(activeProject.annotation_budget);
    setInitPct(activeProject.initial_label_percent);
  }, [activeProject]);

  const { data: rounds = [] } = useQuery<ActiveLearningRound[]>({
    queryKey: ['al-rounds', activeProjectId],
    queryFn: () => apiRequest(`/projects/${activeProjectId}/active-learning/rounds`),
    enabled: !!activeProjectId,
  });

  if (!activeProject) {
    return <EmptyState title="No Active Project" description="Select a project to configure Active Learning." />;
  }

  const weightSum = Number((alpha + beta + gamma).toFixed(2));
  const weightsValid =
    strategy !== 'hybrid' && strategy !== 'adaptive_hybrid' ? true : Math.abs(weightSum - 1.0) <= 0.01;

  const normalizeWeights = () => {
    const tot = alpha + beta + gamma;
    if (tot <= 0) {
      setAlpha(0.4);
      setBeta(0.3);
      setGamma(0.3);
      return;
    }
    const na = Number((alpha / tot).toFixed(2));
    const nb = Number((beta / tot).toFixed(2));
    const ng = Number((1 - na - nb).toFixed(2));
    setAlpha(na);
    setBeta(nb);
    setGamma(Math.max(0, ng));
  };

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setErr(null);
    setMsg(null);
    setBusy(true);
    try {
      await apiRequest(`/projects/${activeProject.id}`, {
        method: 'PATCH',
        body: JSON.stringify({
          active_strategy: strategy,
          uncertainty_method: uMethod,
          diversity_metric: dMetric,
          qbc_method: qMethod,
          weight_alpha: alpha,
          weight_beta: beta,
          weight_gamma: gamma,
          adaptive_weights_enabled: adaptive,
          query_batch_size: batchSize,
          annotation_budget: budget,
          initial_label_percent: initPct,
        }),
      });
      await refreshProjects();
      setMsg('Active Learning configuration saved.');
    } catch (error) {
      setErr(error instanceof Error ? error.message : 'Save failed');
    } finally {
      setBusy(false);
    }
  };

  const runQuery = async () => {
    setErr(null);
    setMsg(null);
    setBusy(true);
    try {
      const round = await apiRequest<ActiveLearningRound>(
        `/projects/${activeProject.id}/active-learning/query`,
        {
          method: 'POST',
          body: JSON.stringify({
            strategy,
            uncertainty_method: uMethod,
            diversity_metric: dMetric,
            qbc_method: qMethod,
            alpha,
            beta,
            gamma,
            budget: batchSize,
            generate_heatmaps: true,
          }),
        }
      );
      await queryClient.invalidateQueries({ queryKey: ['al-rounds', activeProjectId] });
      setMsg(
        `Round #${round.round_number} (${round.strategy_used}): selected ${round.selected_count} informative images for doctor review.`
      );
    } catch (error) {
      setErr(error instanceof Error ? error.message : 'Query execution failed');
    } finally {
      setBusy(false);
    }
  };

  const runExtension = async (kind: 'pseudo' | 'graph') => {
    setErr(null);
    setMsg(null);
    setBusy(true);
    try {
      if (kind === 'pseudo') {
        const res = await apiRequest<{ created: number }>(
          `/projects/${activeProject.id}/extensions/pseudo-label`,
          { method: 'POST', body: JSON.stringify({ confidence_threshold: 0.9, max_candidates: 50 }) }
        );
        setMsg(
          `Experimental Semi-Supervised Pseudo-Labeling tagged ${res.created} high-confidence scans (strictly marked unverified).`
        );
      } else {
        const res = await apiRequest<{ propagated: number }>(
          `/projects/${activeProject.id}/extensions/graph-propagate`,
          {
            method: 'POST',
            body: JSON.stringify({ k_neighbors: 5, min_similarity: 0.75, min_agreement: 0.7 }),
          }
        );
        setMsg(
          `Experimental FAISS k-NN Graph Propagation proposed labels for ${res.propagated} neighbors (strictly marked unverified).`
        );
      }
    } catch (error) {
      setErr(error instanceof Error ? error.message : 'Extension execution failed');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-slate-900">Multi-Strategy Active Learning Engine</h1>
        <p className="text-xs text-slate-500">
          Configure Uncertainty Sampling, Core-Set Diversity, Query-by-Committee, and Hybrid Acquisition H(x) = αU(x) + βD(x) + γQ(x).
        </p>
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
        <Card className="lg:col-span-6">
          <CardHeader title="Acquisition Strategy & Hybrid Weights" />
          <form onSubmit={handleSave} className="space-y-4 p-5 text-xs">
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block font-medium text-slate-700">Primary Strategy</label>
                <select
                  value={strategy}
                  onChange={(e) => setStrategy(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                >
                  <option value="hybrid">Hybrid (U + D + QBC)</option>
                  <option value="uncertainty">Uncertainty Only</option>
                  <option value="diversity">Diversity (Core-Set K-Center)</option>
                  <option value="qbc">Query-by-Committee</option>
                  <option value="random">Random Sampling Baseline</option>
                  <option value="adaptive_hybrid">Adaptive Hybrid (Experimental)</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block font-medium text-slate-700">Uncertainty Metric</label>
                <select
                  value={uMethod}
                  onChange={(e) => setUMethod(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                >
                  <option value="entropy">Normalized Shannon Entropy</option>
                  <option value="least_confidence">Least Confidence (1 - max P)</option>
                  <option value="margin">Margin Sampling (1 - (p1 - p2))</option>
                  <option value="mc_dropout">MC Dropout (Bayesian Uncertainty)</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block font-medium text-slate-700">Diversity Distance</label>
                <select
                  value={dMetric}
                  onChange={(e) => setDMetric(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                >
                  <option value="euclidean">Euclidean (Core-Set L2)</option>
                  <option value="cosine">Cosine Embedding Distance</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block font-medium text-slate-700">Committee Metric</label>
                <select
                  value={qMethod}
                  onChange={(e) => setQMethod(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                >
                  <option value="kl_divergence">KL Divergence / JSD Consensus</option>
                  <option value="vote_entropy">Vote Entropy</option>
                </select>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-3">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-slate-800">
                  Hybrid Weights (α + β + γ = 1.00)
                </span>
                <div className="flex items-center gap-2">
                  <span
                    className={`font-mono font-bold ${
                      weightsValid ? 'text-emerald-700' : 'text-rose-600'
                    }`}
                  >
                    Sum = {weightSum.toFixed(2)}
                  </span>
                  <button
                    type="button"
                    onClick={normalizeWeights}
                    className="rounded border border-slate-300 bg-white px-2 py-0.5 text-[11px] hover:bg-slate-100"
                  >
                    Auto-Normalize
                  </button>
                </div>
              </div>
              {[
                { label: 'α Uncertainty', val: alpha, set: setAlpha },
                { label: 'β Diversity (Core-Set)', val: beta, set: setBeta },
                { label: 'γ Query-by-Committee', val: gamma, set: setGamma },
              ].map((w) => (
                <div key={w.label} className="flex items-center gap-3">
                  <span className="w-36 text-slate-700">{w.label}</span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={w.val}
                    onChange={(e) => w.set(Number(e.target.value))}
                    className="flex-1 accent-medical-600"
                  />
                  <span className="w-10 text-right font-mono font-semibold">{w.val.toFixed(2)}</span>
                </div>
              ))}
              <label className="flex items-center gap-2 pt-1 text-slate-700">
                <input
                  type="checkbox"
                  checked={adaptive}
                  onChange={(e) => setAdaptive(e.target.checked)}
                />
                <span>Enable Experimental Adaptive Weight Scheduler across rounds</span>
              </label>
            </div>

            <div className="grid grid-cols-3 gap-3">
              <div>
                <label className="mb-1 block font-medium text-slate-700">Initial Seed %</label>
                <input
                  type="number"
                  min={5}
                  max={80}
                  value={initPct}
                  onChange={(e) => setInitPct(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-sm"
                />
              </div>
              <div>
                <label className="mb-1 block font-medium text-slate-700">Query Batch Size</label>
                <input
                  type="number"
                  min={1}
                  max={500}
                  value={batchSize}
                  onChange={(e) => setBatchSize(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-sm"
                />
              </div>
              <div>
                <label className="mb-1 block font-medium text-slate-700">Total Budget</label>
                <input
                  type="number"
                  min={1}
                  max={50000}
                  value={budget}
                  onChange={(e) => setBudget(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-sm"
                />
              </div>
            </div>

            <div className="flex flex-wrap gap-2 pt-2">
              <Button type="submit" disabled={busy || !weightsValid}>
                <Save className="h-4 w-4" /> Save Strategy
              </Button>
              <Button type="button" variant="secondary" disabled={busy} onClick={runQuery}>
                <Play className="h-4 w-4" /> Execute Query Batch Now
              </Button>
            </div>
          </form>
        </Card>

        <div className="space-y-6 lg:col-span-6">
          <Card>
            <CardHeader
              title="Experimental Research Extensions (IEEE.pdf)"
              subtitle="Modular extensions explicitly preserving provisional/unverified status"
            />
            <div className="grid gap-3 p-5 sm:grid-cols-2">
              <div className="rounded-lg border border-slate-200 p-3.5">
                <p className="text-xs font-semibold text-slate-800">Semi-Supervised Pseudo-Labeling</p>
                <p className="mt-1 text-[11px] text-slate-500">
                  Tags unlabeled predictions ≥ 0.90 confidence as provisional pseudo_label.
                </p>
                <Button
                  size="sm"
                  variant="outline"
                  className="mt-3"
                  disabled={busy}
                  onClick={() => runExtension('pseudo')}
                >
                  <Sparkles className="h-3.5 w-3.5 text-violet-600" /> Run Pseudo-Labeling
                </Button>
              </div>
              <div className="rounded-lg border border-slate-200 p-3.5">
                <p className="text-xs font-semibold text-slate-800">FAISS Graph Label Propagation</p>
                <p className="mt-1 text-[11px] text-slate-500">
                  Propagates k-NN consensus from verified embeddings (marked propagated_unverified).
                </p>
                <Button
                  size="sm"
                  variant="outline"
                  className="mt-3"
                  disabled={busy}
                  onClick={() => runExtension('graph')}
                >
                  <GitBranch className="h-3.5 w-3.5 text-teal-600" /> Run Graph Propagation
                </Button>
              </div>
            </div>
          </Card>

          <Card>
            <CardHeader title="Active Learning Round History" subtitle={`${rounds.length} round(s) recorded`} />
            <div className="divide-y divide-slate-100 p-4 text-xs">
              {rounds.length === 0 ? (
                <p className="py-6 text-center text-slate-400">
                  No rounds executed yet. Select Initial Pool from Dashboard or run a Query Batch.
                </p>
              ) : (
                rounds.map((r) => (
                  <div key={r.id} className="py-2.5">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-slate-900">
                        Round #{r.round_number} · {r.strategy_used.toUpperCase()}
                      </span>
                      <StatusBadge status={r.status} />
                    </div>
                    <p className="mt-0.5 text-[11px] text-slate-500">
                      Selected: <strong>{r.selected_count}</strong> · Weights (α={r.alpha_weight}, β=
                      {r.beta_weight}, γ={r.gamma_weight})
                    </p>
                    <p className="mt-0.5 text-[11px] text-slate-400">{r.notes}</p>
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
