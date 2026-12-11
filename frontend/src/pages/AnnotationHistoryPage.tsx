import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { apiRequest } from '@/services/api';
import { useProjectContext } from '@/context/ProjectContext';
import { Button, Card, EmptyState, LoadingSpinner } from '@/components/ui';

export function AnnotationHistoryPage() {
  const { activeProject, activeProjectId } = useProjectContext();
  const [mineOnly, setMineOnly] = useState(false);

  const { data: rows = [], isLoading } = useQuery<
    Array<{
      id: number;
      image_id: number;
      label_name: string | null;
      annotator_name: string | null;
      action: string;
      is_verified: boolean;
      notes: string;
      time_spent_seconds: number;
      created_at: string;
    }>
  >({
    queryKey: ['annotation-history', activeProjectId, mineOnly],
    queryFn: () =>
      apiRequest(`/projects/${activeProjectId}/annotations/history?mine_only=${mineOnly}&limit=200`),
    enabled: !!activeProjectId,
  });

  if (!activeProject) {
    return <EmptyState title="No Active Project" description="Select a project to inspect annotation history." />;
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Doctor Annotation History</h1>
          <p className="text-xs text-slate-500">
            Auditable log of expert verifications, AI acceptances, corrections, and measured labeling times.
          </p>
        </div>
        <Button
          size="sm"
          variant={mineOnly ? 'primary' : 'outline'}
          onClick={() => setMineOnly((v) => !v)}
        >
          {mineOnly ? 'Showing Mine Only' : 'Filter: My Submissions'}
        </Button>
      </div>

      {isLoading ? (
        <LoadingSpinner />
      ) : rows.length === 0 ? (
        <EmptyState
          title="No Verified Annotations Recorded"
          description="Submit annotations from the Annotation Workspace to populate the audit trail."
        />
      ) : (
        <Card className="overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-[11px] uppercase text-slate-500">
                <tr>
                  <th className="px-4 py-3">Scan ID</th>
                  <th className="px-4 py-3">Doctor</th>
                  <th className="px-4 py-3">Action</th>
                  <th className="px-4 py-3">Verified Label</th>
                  <th className="px-4 py-3">Time Spent</th>
                  <th className="px-4 py-3">Notes</th>
                  <th className="px-4 py-3 text-right">Inspect</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {rows.map((r) => (
                  <tr key={r.id}>
                    <td className="px-4 py-3 font-mono font-semibold">#{r.image_id}</td>
                    <td className="px-4 py-3">{r.annotator_name || 'Clinician'}</td>
                    <td className="px-4 py-3">
                      <span className="rounded bg-slate-100 px-2 py-0.5 text-[11px] font-medium">
                        {r.action}
                      </span>
                    </td>
                    <td className="px-4 py-3 font-semibold text-emerald-700">
                      {r.label_name || 'Rejected'}
                    </td>
                    <td className="px-4 py-3 font-mono">{r.time_spent_seconds.toFixed(1)}s</td>
                    <td className="max-w-xs truncate px-4 py-3 text-slate-500">{r.notes || '—'}</td>
                    <td className="px-4 py-3 text-right">
                      <Link to={`/viewer/${r.image_id}`}>
                        <Button size="sm" variant="outline">View</Button>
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
