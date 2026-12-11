import React, { useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { CheckCircle2, Layers, RefreshCw } from 'lucide-react';
import { apiRequest } from '@/services/api';
import { useAuth } from '@/context/AuthContext';
import { useProjectContext } from '@/context/ProjectContext';
import { Button, Card, CardHeader, EmptyState, LoadingSpinner } from '@/components/ui';
import type { ModelVersion } from '@/types';

export function ModelVersionsPage() {
  const { user } = useAuth();
  const { activeProject, activeProjectId } = useProjectContext();
  const queryClient = useQueryClient();
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [msg, setMsg] = useState<string | null>(null);

  const { data: versions = [], isLoading } = useQuery<ModelVersion[]>({
    queryKey: ['model-versions', activeProjectId],
    queryFn: () => apiRequest<ModelVersion[]>(`/projects/${activeProjectId}/models`),
    enabled: !!activeProjectId,
    refetchInterval: 4000,
  });

  if (!activeProject) {
    return <EmptyState title="No Active Project" description="Select a project to manage model versions." />;
  }

  const inspectModel = versions.find((v) => v.id === selectedId) || versions[0] || null;
  const evalBlock = inspectModel?.metrics_json?.test || inspectModel?.metrics_json?.val;

  const handleActivate = async (modelId: number) => {
    await apiRequest(`/projects/${activeProject.id}/models/${modelId}/activate`, { method: 'POST' });
    await queryClient.invalidateQueries({ queryKey: ['model-versions', activeProjectId] });
    setMsg('Active model version updated.');
  };

  const handleRepredict = async () => {
    const res = await apiRequest<{ model_version_tag: string; predicted_count: number }>(
      `/projects/${activeProject.id}/predict`,
      { method: 'POST' }
    );
    setMsg(
      `Re-ran ${res.model_version_tag} provisional predictions on ${res.predicted_count} unlabeled pool images.`
    );
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Model Version Registry (V1, V2…)</h1>
          <p className="text-xs text-slate-500">
            Track checkpoints across Active Learning iterations with untouched test set metrics and calibration (ECE).
          </p>
        </div>
        {user?.role === 'admin' && versions.length > 0 && (
          <Button size="sm" variant="secondary" onClick={handleRepredict}>
            <RefreshCw className="h-3.5 w-3.5" /> Re-Predict Unlabeled Pool
          </Button>
        )}
      </div>

      {msg && (
        <div className="rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-2 text-xs text-emerald-800">
          {msg}
        </div>
      )}

      {isLoading ? (
        <LoadingSpinner />
      ) : versions.length === 0 ? (
        <EmptyState
          title="No Trained Model Versions"
          description="Verify initial seed annotations and run Model Training to create V1."
        />
      ) : (
        <div className="grid gap-6 lg:grid-cols-12">
          <Card className="lg:col-span-6">
            <CardHeader title="Checkpoints" subtitle={`${versions.length} version(s)`} />
            <div className="divide-y divide-slate-100 p-4">
              {versions.map((v) => (
                <div
                  key={v.id}
                  onClick={() => setSelectedId(v.id)}
                  className={`flex cursor-pointer flex-wrap items-center justify-between gap-3 rounded-lg p-3 ${
                    inspectModel?.id === v.id ? 'bg-medical-50' : 'hover:bg-slate-50'
                  }`}
                >
                  <div>
                    <div className="flex items-center gap-2">
                      <Layers className="h-4 w-4 text-medical-600" />
                      <span className="text-sm font-bold text-slate-900">{v.version_tag}</span>
                      <span className="rounded bg-slate-100 px-2 py-0.5 text-[10px] font-medium">
                        {v.backbone}
                      </span>
                      {v.is_active && (
                        <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2 py-0.5 text-[10px] font-semibold text-emerald-800">
                          <CheckCircle2 className="h-3 w-3" /> Active
                        </span>
                      )}
                    </div>
                    <p className="mt-1 text-xs text-slate-500">
                      Trained on <strong>{v.training_samples_count}</strong> verified scans · Val F1:{' '}
                      <strong>{v.val_macro_f1 != null ? (v.val_macro_f1 * 100).toFixed(1) + '%' : '—'}</strong> · Test F1:{' '}
                      <strong>{v.test_macro_f1 != null ? (v.test_macro_f1 * 100).toFixed(1) + '%' : '—'}</strong>
                    </p>
                  </div>
                  {user?.role === 'admin' && !v.is_active && (
                    <Button
                      size="sm"
                      variant="outline"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleActivate(v.id);
                      }}
                    >
                      Set Active
                    </Button>
                  )}
                </div>
              ))}
            </div>
          </Card>

          <Card className="lg:col-span-6">
            <CardHeader
              title={inspectModel ? `${inspectModel.version_tag} Clinical Metrics & Confusion Matrix` : 'Metrics'}
              subtitle={inspectModel?.metrics_json?.test ? 'Evaluated on Untouched Held-Out Test Split' : 'Validation Metrics'}
            />
            {evalBlock ? (
              <div className="space-y-4 p-5 text-xs">
                <div className="grid grid-cols-3 gap-3">
                  {[
                    ['Accuracy', evalBlock.accuracy],
                    ['Macro F1', evalBlock.macro_f1],
                    ['Balanced Acc', evalBlock.balanced_accuracy],
                    ['Precision', evalBlock.precision],
                    ['Recall / Sens', evalBlock.sensitivity],
                    ['Specificity', evalBlock.specificity],
                    ['AUROC', evalBlock.auroc],
                    ['Calib. ECE', evalBlock.ece],
                  ].map(([lbl, val]) => (
                    <div key={String(lbl)} className="rounded-lg border border-slate-200 p-2.5">
                      <span className="block text-[10px] text-slate-500">{lbl}</span>
                      <span className="font-mono text-sm font-bold text-slate-900">
                        {val != null ? Number(val).toFixed(4) : '—'}
                      </span>
                    </div>
                  ))}
                </div>

                <div>
                  <p className="mb-1.5 font-semibold text-slate-700">Class-wise F1 Score</p>
                  <div className="flex flex-wrap gap-2">
                    {Object.entries(evalBlock.class_wise_f1 || {}).map(([cname, f1]) => (
                      <span
                        key={cname}
                        className="rounded-lg bg-slate-100 px-2.5 py-1 font-mono text-[11px]"
                      >
                        {cname}: <strong>{Number(f1).toFixed(3)}</strong>
                      </span>
                    ))}
                  </div>
                </div>

                <div>
                  <p className="mb-1.5 font-semibold text-slate-700">Confusion Matrix</p>
                  <div className="overflow-x-auto">
                    <table className="w-full border-collapse text-center font-mono text-xs">
                      <thead>
                        <tr>
                          <th className="border border-slate-200 bg-slate-50 p-1.5 text-[10px]">True \ Pred</th>
                          {activeProject.label_classes.map((c) => (
                            <th key={c.id} className="border border-slate-200 bg-slate-50 p-1.5 text-[10px]">
                              {c.name}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {evalBlock.confusion_matrix.map((row, rIdx) => (
                          <tr key={rIdx}>
                            <td className="border border-slate-200 bg-slate-50 p-1.5 text-[10px] font-semibold">
                              {activeProject.label_classes[rIdx]?.name ?? rIdx}
                            </td>
                            {row.map((cell, cIdx) => (
                              <td
                                key={cIdx}
                                className={`border border-slate-200 p-1.5 ${
                                  rIdx === cIdx ? 'bg-emerald-50 font-bold text-emerald-800' : ''
                                }`}
                              >
                                {cell}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            ) : (
              <p className="p-6 text-xs text-slate-400">No evaluation matrix stored for this model.</p>
            )}
          </Card>
        </div>
      )}
    </div>
  );
}
