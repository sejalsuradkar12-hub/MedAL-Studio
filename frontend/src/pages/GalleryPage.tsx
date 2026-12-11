import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { Eye, Search } from 'lucide-react';
import { apiRequest, getImageFileUrl } from '@/services/api';
import { useProjectContext } from '@/context/ProjectContext';
import { Button, Card, EmptyState, LoadingSpinner, StatusBadge } from '@/components/ui';
import type { ImageSummary } from '@/types';

export function GalleryPage() {
  const { activeProject, activeProjectId } = useProjectContext();
  const [splitGroup, setSplitGroup] = useState('');
  const [status, setStatus] = useState('');
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(1);

  const { data, isLoading } = useQuery<{
    total: number;
    page: number;
    page_size: number;
    items: ImageSummary[];
  }>({
    queryKey: ['gallery-images', activeProjectId, splitGroup, status, search, page],
    queryFn: () => {
      const qs = new URLSearchParams({ page: String(page), page_size: '24' });
      if (splitGroup) qs.set('split_group', splitGroup);
      if (status) qs.set('annotation_status', status);
      if (search) qs.set('search', search);
      return apiRequest(`/projects/${activeProjectId}/images?${qs.toString()}`);
    },
    enabled: !!activeProjectId,
  });

  if (!activeProject) {
    return <EmptyState title="No Active Project" description="Select a project to browse scans." />;
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Medical Image Gallery</h1>
          <p className="text-xs text-slate-500">
            Inspect splits, doctor-verified labels, and provisional AI predictions across {data?.total ?? 0} images.
          </p>
        </div>
      </div>

      <Card className="flex flex-wrap items-center gap-3 p-4">
        <div className="relative flex-1 min-w-[200px]">
          <Search className="absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
          <input
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            placeholder="Filter by filename..."
            className="w-full rounded-lg border border-slate-300 py-1.5 pl-9 pr-3 text-sm"
          />
        </div>
        <select
          value={splitGroup}
          onChange={(e) => {
            setSplitGroup(e.target.value);
            setPage(1);
          }}
          className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
        >
          <option value="">All Splits</option>
          <option value="train_pool">Train Pool</option>
          <option value="val">Validation</option>
          <option value="test">Untouched Test</option>
        </select>
        <select
          value={status}
          onChange={(e) => {
            setStatus(e.target.value);
            setPage(1);
          }}
          className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
        >
          <option value="">All Statuses</option>
          <option value="doctor_verified">Doctor Verified</option>
          <option value="doctor_corrected">Doctor Corrected</option>
          <option value="awaiting_review">Awaiting Active Review</option>
          <option value="awaiting_initial_label">Initial Seed Queue</option>
          <option value="ai_predicted">AI Provisional (Unverified)</option>
          <option value="unlabeled">Unlabeled</option>
          <option value="pseudo_label">Pseudo-Label (Unverified)</option>
          <option value="propagated_unverified">Graph Propagated (Unverified)</option>
        </select>
      </Card>

      {isLoading ? (
        <LoadingSpinner />
      ) : !data || data.items.length === 0 ? (
        <EmptyState
          title="No Matching Scans"
          description="Upload a dataset or adjust your split/status filters."
        />
      ) : (
        <>
          <div className="grid gap-4 sm:grid-cols-2 md:grid-cols-3 xl:grid-cols-4">
            {data.items.map((img) => (
              <Card key={img.id} className="overflow-hidden">
                <div className="relative h-44 bg-black">
                  <img
                    src={getImageFileUrl(img.id, { thumb: true })}
                    alt={img.filename}
                    className="h-full w-full object-contain"
                  />
                  <span className="absolute left-2 top-2 rounded bg-navy-950/80 px-2 py-0.5 font-mono text-[10px] text-sky-300">
                    {img.split_group}
                  </span>
                  {img.hybrid_score != null && (
                    <span className="absolute right-2 top-2 rounded bg-amber-600/90 px-2 py-0.5 font-mono text-[10px] text-white">
                      H={img.hybrid_score.toFixed(2)}
                    </span>
                  )}
                </div>
                <div className="space-y-2 p-3.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate text-xs font-semibold text-slate-900">
                      {img.filename}
                    </span>
                    <span className="text-[10px] text-slate-400">{img.modality}</span>
                  </div>
                  <StatusBadge status={img.annotation_status} />
                  <div className="text-[11px] text-slate-600">
                    {img.verified_label_name ? (
                      <span>
                        Verified Label: <strong className="text-emerald-700">{img.verified_label_name}</strong>
                      </span>
                    ) : img.ai_predicted_label_name ? (
                      <span>
                        AI Proposal: <strong className="text-amber-700">{img.ai_predicted_label_name}</strong> (
                        {((img.ai_confidence ?? 0) * 100).toFixed(1)}%)
                      </span>
                    ) : (
                      <span className="text-slate-400">No prediction yet</span>
                    )}
                  </div>
                  <div className="flex gap-2 pt-1">
                    <Link to={`/viewer/${img.id}`} className="flex-1">
                      <Button size="sm" variant="outline" className="w-full">
                        <Eye className="h-3.5 w-3.5" /> Inspect
                      </Button>
                    </Link>
                    {img.split_group === 'train_pool' && (
                      <Link to={`/annotate/${img.id}`} className="flex-1">
                        <Button size="sm" className="w-full">Annotate</Button>
                      </Link>
                    )}
                  </div>
                </div>
              </Card>
            ))}
          </div>

          <div className="flex items-center justify-between pt-2">
            <span className="text-xs text-slate-500">
              Page {data.page} · Total {data.total} images
            </span>
            <div className="flex gap-2">
              <Button
                size="sm"
                variant="outline"
                disabled={page <= 1}
                onClick={() => setPage((p) => p - 1)}
              >
                Previous
              </Button>
              <Button
                size="sm"
                variant="outline"
                disabled={page * data.page_size >= data.total}
                onClick={() => setPage((p) => p + 1)}
              >
                Next
              </Button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
