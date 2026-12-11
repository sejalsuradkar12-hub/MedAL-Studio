import React from 'react';
import { Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { CheckCircle2, ClipboardList, Eye, History, Stethoscope } from 'lucide-react';
import { apiRequest } from '@/services/api';
import { useAuth } from '@/context/AuthContext';
import { useProjectContext } from '@/context/ProjectContext';
import {
  Button,
  Card,
  CardHeader,
  EmptyState,
  LoadingSpinner,
  StatCard,
  StatusBadge,
} from '@/components/ui';
import type { ImageSummary } from '@/types';

export function DoctorDashboardPage() {
  const { user } = useAuth();
  const { projects, activeProject, activeProjectId, setActiveProjectId } = useProjectContext();

  const { data: queueData, isLoading: qLoading } = useQuery<{ total: number; items: ImageSummary[] }>({
    queryKey: ['doctor-queue-preview', activeProjectId],
    queryFn: () => apiRequest(`/projects/${activeProjectId}/queue?status_filter=pending&page_size=8`),
    enabled: !!activeProjectId,
  });

  const { data: myHistory = [] } = useQuery<
    Array<{
      id: number;
      image_id: number;
      action: string;
      label_name: string | null;
      time_spent_seconds: number;
      created_at: string;
    }>
  >({
    queryKey: ['my-annotations', activeProjectId],
    queryFn: () => apiRequest(`/projects/${activeProjectId}/annotations/history?mine_only=true&limit=10`),
    enabled: !!activeProjectId,
  });

  if (!activeProject) {
    return (
      <EmptyState
        title="No Assigned Projects Yet"
        description="Ask an administrator to create a medical imaging project and assign your account."
      />
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-slate-900">
            Welcome, {user?.full_name}
          </h1>
          <p className="text-xs text-slate-500">
            {user?.specialty || 'Clinical Expert'} · Reviewing <strong>{activeProject.name}</strong>
          </p>
        </div>
        <Link to="/annotate">
          <Button>
            <Eye className="h-4 w-4" /> Start Reviewing Queue
          </Button>
        </Link>
      </div>

      <div className="grid gap-4 sm:grid-cols-3">
        <StatCard
          label="Pending Review Queue"
          value={queueData?.total ?? 0}
          subtext="Prioritized by Active Learning informativeness"
          icon={<ClipboardList className="h-5 w-5" />}
          accent="blue"
        />
        <StatCard
          label="Your Verified Submissions"
          value={myHistory.length}
          subtext="In current project (recent 10 shown)"
          icon={<CheckCircle2 className="h-5 w-5" />}
          accent="emerald"
        />
        <StatCard
          label="Assigned Projects"
          value={projects.length}
          subtext="Switch active project in sidebar or below"
          icon={<Stethoscope className="h-5 w-5" />}
          accent="teal"
        />
      </div>

      <div className="grid gap-6 lg:grid-cols-12">
        <Card className="lg:col-span-7">
          <CardHeader
            title="Top Priority Cases Awaiting Review"
            subtitle="AI predictions shown below are provisional until you accept, correct, or reject"
            action={
              <Link to="/review-queue">
                <Button size="sm" variant="outline">View Full Queue</Button>
              </Link>
            }
          />
          <div className="p-4">
            {qLoading ? (
              <LoadingSpinner label="Loading prioritized queue..." />
            ) : !queueData || queueData.items.length === 0 ? (
              <EmptyState
                title="Review Queue Clear"
                description="All currently queued scans have been reviewed. An admin can run the next Active Learning query batch."
              />
            ) : (
              <div className="divide-y divide-slate-100">
                {queueData.items.map((item) => (
                  <div key={item.id} className="flex flex-wrap items-center justify-between gap-3 py-3">
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-2">
                        <span className="text-xs font-semibold text-slate-900">{item.filename}</span>
                        <StatusBadge status={item.annotation_status} />
                      </div>
                      <p className="mt-0.5 text-[11px] text-slate-500">
                        {item.ai_predicted_label_name
                          ? `Provisional AI: ${item.ai_predicted_label_name} (${((item.ai_confidence ?? 0) * 100).toFixed(1)}%)`
                          : 'Initial seed annotation — no AI prediction yet'}
                      </p>
                      {item.selection_reason && (
                        <p className="mt-0.5 text-[11px] text-sky-700">{item.selection_reason}</p>
                      )}
                    </div>
                    <Link to={`/annotate/${item.id}`}>
                      <Button size="sm">Review</Button>
                    </Link>
                  </div>
                ))}
              </div>
            )}
          </div>
        </Card>

        <Card className="lg:col-span-5">
          <CardHeader
            title="Assigned Projects & Recent Activity"
            action={
              <Link to="/history">
                <Button size="sm" variant="ghost">
                  <History className="h-3.5 w-3.5" /> Full History
                </Button>
              </Link>
            }
          />
          <div className="space-y-4 p-4">
            <div className="space-y-2">
              {projects.map((p) => (
                <button
                  key={p.id}
                  onClick={() => setActiveProjectId(p.id)}
                  className={`flex w-full items-center justify-between rounded-lg border px-3 py-2 text-left text-xs ${
                    p.id === activeProjectId
                      ? 'border-medical-500 bg-medical-50/70'
                      : 'border-slate-200 hover:bg-slate-50'
                  }`}
                >
                  <div>
                    <span className="font-semibold text-slate-900">{p.name}</span>
                    <span className="block text-[11px] text-slate-500">
                      {p.modality} · {p.label_classes.map((c) => c.name).join(', ')}
                    </span>
                  </div>
                  <span className="rounded bg-slate-100 px-2 py-0.5 text-[10px] font-medium uppercase">
                    {p.active_strategy}
                  </span>
                </button>
              ))}
            </div>

            <div className="border-t border-slate-100 pt-3">
              <p className="mb-2 text-xs font-semibold text-slate-700">Your Recent Submissions</p>
              {myHistory.length === 0 ? (
                <p className="text-xs text-slate-400">No annotations submitted yet.</p>
              ) : (
                <div className="space-y-1.5">
                  {myHistory.slice(0, 5).map((h) => (
                    <div key={h.id} className="flex items-center justify-between text-xs">
                      <span className="text-slate-700">
                        Scan #{h.image_id} · <strong>{h.label_name || 'Rejected'}</strong>
                      </span>
                      <span className="text-[11px] text-slate-400">
                        {h.action} ({h.time_spent_seconds.toFixed(0)}s)
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </Card>
      </div>
    </div>
  );
}
