import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { ArrowRight } from 'lucide-react';
import { apiRequest, getImageFileUrl } from '@/services/api';
import { useProjectContext } from '@/context/ProjectContext';
import { Button, Card, EmptyState, LoadingSpinner, StatusBadge } from '@/components/ui';
import type { ImageSummary } from '@/types';

export function ReviewQueuePage() {
  const { activeProject, activeProjectId } = useProjectContext();
  const [filter, setFilter] = useState<'pending' | 'all_unverified' | 'completed'>('pending');

  const { data, isLoading } = useQuery<{ total: number; items: ImageSummary[] }>({
    queryKey: ['review-queue-page', activeProjectId, filter],
    queryFn: () => apiRequest(`/projects/${activeProjectId}/queue?status_filter=${filter}&page_size=60`),
    enabled: !!activeProjectId,
  });

  if (!activeProject) {
    return <EmptyState title="No Active Project" description="Select a project to inspect its Active Learning queue." />;
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Active Learning Review Queue</h1>
          <p className="text-xs text-slate-500">
            Images ranked by informativeness (Uncertainty, Diversity, QBC & Hybrid acquisition) with explainable reasons.
          </p>
        </div>
        <div className="flex gap-2">
          {(['pending', 'all_unverified', 'completed'] as const).map((f) => (
            <Button
              key={f}
              size="sm"
              variant={filter === f ? 'primary' : 'outline'}
              onClick={() => setFilter(f)}
            >
              {f === 'pending' ? 'Pending Queue' : f === 'all_unverified' ? 'All Unverified' : 'Verified History'}
            </Button>
          ))}
        </div>
      </div>

      {isLoading ? (
        <LoadingSpinner />
      ) : !data || data.items.length === 0 ? (
        <EmptyState
          title="Queue Empty"
          description="No images match this filter. An admin can select the initial pool or execute a new Active Learning query batch."
        />
      ) : (
        <Card className="overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-[11px] uppercase text-slate-500">
                <tr>
                  <th className="px-4 py-3">Scan</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3">AI Proposal</th>
                  <th className="px-4 py-3">U / D / Q / Hybrid</th>
                  <th className="px-4 py-3">Selection Rationale</th>
                  <th className="px-4 py-3 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {data.items.map((item) => (
                  <tr key={item.id} className="hover:bg-slate-50/70">
                    <td className="px-4 py-3">
                      <div className="flex items-center gap-2.5">
                        <img
                          src={getImageFileUrl(item.id, { thumb: true })}
                          alt={item.filename}
                          className="h-10 w-10 rounded border border-slate-200 bg-black object-cover"
                        />
                        <div>
                          <span className="block font-semibold text-slate-900">{item.filename}</span>
                          <span className="text-[10px] text-slate-400">{item.modality}</span>
                        </div>
                      </div>
                    </td>
                    <td className="px-4 py-3">
                      <StatusBadge status={item.annotation_status} />
                    </td>
                    <td className="px-4 py-3">
                      {item.ai_predicted_label_name ? (
                        <span>
                          <strong>{item.ai_predicted_label_name}</strong>{' '}
                          <span className="text-slate-500">
                            ({((item.ai_confidence ?? 0) * 100).toFixed(1)}%)
                          </span>
                        </span>
                      ) : (
                        <span className="text-slate-400">—</span>
                      )}
                    </td>
                    <td className="px-4 py-3 font-mono text-[11px]">
                      {item.hybrid_score != null ? (
                        <span>
                          {item.uncertainty_score?.toFixed(2) ?? '0.00'} /{' '}
                          {item.diversity_score?.toFixed(2) ?? '0.00'} /{' '}
                          {item.qbc_score?.toFixed(2) ?? '0.00'} /{' '}
                          <strong className="text-medical-700">{item.hybrid_score.toFixed(2)}</strong>
                        </span>
                      ) : (
                        <span className="text-slate-400">Initial seed</span>
                      )}
                    </td>
                    <td className="max-w-xs px-4 py-3 text-[11px] text-slate-600">
                      {item.selection_reason || '—'}
                    </td>
                    <td className="px-4 py-3 text-right">
                      <Link to={`/annotate/${item.id}`}>
                        <Button size="sm">
                          Review <ArrowRight className="h-3.5 w-3.5" />
                        </Button>
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
}
