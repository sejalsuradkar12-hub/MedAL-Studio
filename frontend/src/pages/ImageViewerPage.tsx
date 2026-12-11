import React from 'react';
import { Link, useParams } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { ArrowLeft, GitBranch, History, ShieldAlert } from 'lucide-react';
import { apiRequest } from '@/services/api';
import { MedicalImageCanvas } from '@/annotation/MedicalImageCanvas';
import { Button, Card, CardHeader, EmptyState, LoadingSpinner, StatusBadge } from '@/components/ui';
import type { ImageDetail } from '@/types';

export function ImageViewerPage() {
  const { imageId } = useParams();
  const numericId = imageId ? Number(imageId) : null;

  const { data: detail, isLoading } = useQuery<ImageDetail>({
    queryKey: ['image-detail', numericId],
    queryFn: () => apiRequest<ImageDetail>(`/images/${numericId}`),
    enabled: !!numericId,
  });

  const { data: history = [] } = useQuery<
    Array<{
      id: number;
      actor_type: string;
      actor_name: string | null;
      previous_status: string;
      new_status: string;
      previous_label: string | null;
      new_label: string | null;
      notes: string;
      created_at: string;
    }>
  >({
    queryKey: ['image-history', numericId],
    queryFn: () => apiRequest(`/images/${numericId}/history`),
    enabled: !!numericId,
  });

  if (!numericId) {
    return (
      <EmptyState
        title="No Scan Selected"
        description="Choose a medical scan from the Gallery or Active Learning Review Queue."
        action={
          <Link to="/gallery">
            <Button>Open Image Gallery</Button>
          </Link>
        }
      />
    );
  }

  if (isLoading || !detail) return <LoadingSpinner />;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <Link to="/gallery">
            <Button size="sm" variant="outline">
              <ArrowLeft className="h-3.5 w-3.5" /> Back to Gallery
            </Button>
          </Link>
          <div>
            <h1 className="text-lg font-bold text-slate-900">{detail.filename}</h1>
            <p className="text-xs text-slate-500">
              {detail.modality} · {detail.width}×{detail.height}px · Split: <strong>{detail.split_group}</strong>
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <StatusBadge status={detail.annotation_status} />
          {detail.split_group === 'train_pool' && (
            <Link to={`/annotate/${detail.id}`}>
              <Button size="sm">Open in Annotation Workspace</Button>
            </Link>
          )}
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-12">
        <div className="lg:col-span-7">
          <MedicalImageCanvas
            imageId={detail.id}
            filename={detail.filename}
            hasHeatmap={detail.has_heatmap}
            regionProposals={detail.region_proposals}
            heightClass="h-[520px]"
          />
        </div>

        <div className="space-y-4 lg:col-span-5">
          <Card>
            <CardHeader title="Diagnostic Status & AI Probabilities" />
            <div className="space-y-3 p-4 text-xs">
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                <span className="text-[11px] font-semibold uppercase text-slate-500">
                  Doctor Verified Label
                </span>
                <p className="mt-1 text-sm font-bold text-emerald-700">
                  {detail.verified_label_name || 'Pending Clinical Verification'}
                </p>
              </div>

              {detail.ai_predicted_label_name && (
                <div className="rounded-lg border border-amber-200 bg-amber-50/70 p-3">
                  <div className="flex items-center justify-between">
                    <span className="flex items-center gap-1 text-[11px] font-semibold uppercase text-amber-800">
                      <ShieldAlert className="h-3.5 w-3.5" />
                      Provisional AI Prediction (Unverified)
                    </span>
                    <span className="font-mono font-bold text-amber-900">
                      {((detail.ai_confidence ?? 0) * 100).toFixed(1)}%
                    </span>
                  </div>
                  <p className="mt-1 text-sm font-semibold text-slate-900">
                    {detail.ai_predicted_label_name}
                  </p>
                  <div className="mt-2 space-y-1">
                    {Object.entries(detail.probabilities).map(([cls, p]) => (
                      <div key={cls} className="flex items-center gap-2">
                        <span className="w-24 truncate text-slate-600">{cls}</span>
                        <div className="h-1.5 flex-1 rounded-full bg-amber-100">
                          <div
                            className="h-full rounded-full bg-amber-500"
                            style={{ width: `${Math.round(p * 100)}%` }}
                          />
                        </div>
                        <span className="w-12 text-right font-mono">{(p * 100).toFixed(1)}%</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {detail.committee_votes.length > 0 && (
                <div className="rounded-lg border border-slate-200 p-3">
                  <p className="mb-2 flex items-center gap-1 font-semibold text-slate-700">
                    <GitBranch className="h-3.5 w-3.5 text-teal-600" />
                    Query-by-Committee Members ({detail.committee_votes.length})
                  </p>
                  <div className="space-y-1.5">
                    {detail.committee_votes.map((cv) => (
                      <div key={cv.member_index} className="flex justify-between text-[11px]">
                        <span className="text-slate-600">
                          Model #{cv.member_index + 1} ({cv.backbone})
                        </span>
                        <span className="font-mono">
                          {Object.entries(cv.probabilities)
                            .map(([k, v]) => `${k}:${(v * 100).toFixed(0)}%`)
                            .join(' · ')}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {detail.multi_annotator_summary && (
                <div className="rounded-lg border border-indigo-200 bg-indigo-50/70 p-3">
                  <p className="font-semibold text-indigo-900">Multi-Annotator Inter-Rater Summary</p>
                  <p className="mt-1 text-indigo-800">
                    Annotators: {detail.multi_annotator_summary.annotator_count} · Agreement:{' '}
                    {(detail.multi_annotator_summary.agreement_ratio * 100).toFixed(0)}% ·{' '}
                    {detail.multi_annotator_summary.has_conflict ? 'Disagreement Flagged' : 'Consensus'}
                  </p>
                </div>
              )}
            </div>
          </Card>

          <Card>
            <CardHeader
              title="Provenance & Annotation History"
              action={<History className="h-4 w-4 text-slate-400" />}
            />
            <div className="max-h-64 divide-y divide-slate-100 overflow-y-auto p-4 text-xs">
              {history.length === 0 ? (
                <p className="text-slate-400">No history events yet.</p>
              ) : (
                history.map((h) => (
                  <div key={h.id} className="py-2">
                    <div className="flex justify-between font-semibold text-slate-800">
                      <span>{h.new_status}</span>
                      <span className="text-[10px] text-slate-400">{h.actor_type}</span>
                    </div>
                    <p className="text-[11px] text-slate-600">{h.notes}</p>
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
