import React, { useEffect, useRef, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import {
  AlertCircle,
  Check,
  ChevronLeft,
  ChevronRight,
  Clock,
  Edit3,
  Keyboard,
  ShieldAlert,
  XCircle,
} from 'lucide-react';
import { apiRequest } from '@/services/api';
import { useProjectContext } from '@/context/ProjectContext';
import { MedicalImageCanvas } from '@/annotation/MedicalImageCanvas';
import { Button, Card, EmptyState, LoadingSpinner, StatusBadge } from '@/components/ui';
import type { ImageDetail, ImageSummary } from '@/types';

export function AnnotationWorkspacePage() {
  const { imageId } = useParams();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { activeProject, activeProjectId } = useProjectContext();

  const [selectedClassId, setSelectedClassId] = useState<number | null>(null);
  const [notes, setNotes] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [feedbackMsg, setFeedbackMsg] = useState<string | null>(null);
  const [feedbackErr, setFeedbackErr] = useState<string | null>(null);

  const openedAtRef = useRef<number>(Date.now());
  const [elapsedSec, setElapsedSec] = useState<number>(0);

  const { data: queueData, isLoading: qLoading } = useQuery<{ total: number; items: ImageSummary[] }>({
    queryKey: ['annotation-workspace-queue', activeProjectId],
    queryFn: () => apiRequest(`/projects/${activeProjectId}/queue?status_filter=pending&page_size=100`),
    enabled: !!activeProjectId,
  });

  const queueItems = queueData?.items || [];
  const currentId = imageId ? Number(imageId) : queueItems[0]?.id ?? null;
  const currentIndex = queueItems.findIndex((i) => i.id === currentId);

  const { data: detail, isLoading: dLoading } = useQuery<ImageDetail>({
    queryKey: ['image-detail', currentId],
    queryFn: () => apiRequest<ImageDetail>(`/images/${currentId}`),
    enabled: !!currentId,
  });

  useEffect(() => {
    openedAtRef.current = Date.now();
    setElapsedSec(0);
    setNotes('');
    setSelectedClassId(null);
    const timer = window.setInterval(() => {
      setElapsedSec(Math.round((Date.now() - openedAtRef.current) / 1000));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [currentId]);

  const submitAction = async (
    action: 'initial_label' | 'accept_ai' | 'correct_ai' | 'reject_ai',
    classOverride?: number
  ) => {
    if (!currentId) return;
    const spent = Math.max(1, Math.round((Date.now() - openedAtRef.current) / 1000));
    const chosenClass = classOverride ?? selectedClassId;

    setSubmitting(true);
    setFeedbackErr(null);
    setFeedbackMsg(null);
    try {
      await apiRequest(`/images/${currentId}/annotate`, {
        method: 'POST',
        body: JSON.stringify({
          action,
          label_class_id: action === 'accept_ai' || action === 'reject_ai' ? null : chosenClass,
          notes,
          time_spent_seconds: spent,
        }),
      });
      setFeedbackMsg(`Scan #${currentId} verified (${action.replace(/_/g, ' ')}) in ${spent}s.`);
      setSelectedClassId(null);
      setNotes('');
      await queryClient.invalidateQueries({ queryKey: ['annotation-workspace-queue', activeProjectId] });
      await queryClient.invalidateQueries({ queryKey: ['image-detail', currentId] });
      await queryClient.invalidateQueries({ queryKey: ['project-dashboard', activeProjectId] });

      // Advance smoothly to next item in queue if available
      const nextItem = queueItems.find((i) => i.id !== currentId);
      if (nextItem) {
        navigate(`/annotate/${nextItem.id}`);
      }
    } catch (err) {
      setFeedbackErr(err instanceof Error ? err.message : 'Submission failed');
    } finally {
      setSubmitting(false);
    }
  };

  // Keyboard shortcuts for clinical speed
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement
      ) {
        return;
      }
      if (!activeProject || !detail) return;
      const key = e.key.toLowerCase();
      if (key >= '1' && key <= '9') {
        const idx = Number(key) - 1;
        const cls = activeProject.label_classes[idx];
        if (cls) setSelectedClassId(cls.id);
      } else if (key === 'a' && detail.ai_predicted_label_name) {
        submitAction('accept_ai');
      } else if (key === 'r') {
        submitAction('reject_ai');
      } else if (key === 'enter' && selectedClassId) {
        submitAction(detail.ai_predicted_label_name ? 'correct_ai' : 'initial_label');
      } else if (e.key === 'ArrowRight' && currentIndex >= 0 && currentIndex + 1 < queueItems.length) {
        navigate(`/annotate/${queueItems[currentIndex + 1].id}`);
      } else if (e.key === 'ArrowLeft' && currentIndex > 0) {
        navigate(`/annotate/${queueItems[currentIndex - 1].id}`);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  });

  if (!activeProject) {
    return <EmptyState title="No Active Project" description="Select a project to start annotating." />;
  }

  if (qLoading) return <LoadingSpinner label="Loading clinical queue..." />;

  if (!currentId) {
    return (
      <EmptyState
        title="No Pending Images in Review Queue"
        description="Ask an administrator to select the initial 20% pool or run an Active Learning query round, or inspect scans directly from the Image Gallery."
        action={
          <div className="flex gap-2">
            <Link to="/gallery">
              <Button variant="outline">Browse Image Gallery</Button>
            </Link>
            <Link to="/admin">
              <Button>Go to Dashboard</Button>
            </Link>
          </div>
        }
      />
    );
  }

  if (dLoading || !detail) return <LoadingSpinner />;

  return (
    <div className="space-y-4">
      {/* Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 shadow-sm">
        <div className="flex items-center gap-3">
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-base font-bold text-slate-900">Clinical Annotation Workspace</h1>
              <StatusBadge status={detail.annotation_status} />
            </div>
            <p className="text-xs text-slate-500">
              Queue remaining: <strong>{queueItems.length}</strong> · Scan #{detail.id} ({detail.filename})
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <span className="inline-flex items-center gap-1 rounded-lg bg-slate-100 px-2.5 py-1 font-mono text-xs text-slate-700">
            <Clock className="h-3.5 w-3.5 text-medical-600" />
            {elapsedSec}s
          </span>
          <Button
            size="sm"
            variant="outline"
            disabled={currentIndex <= 0}
            onClick={() => navigate(`/annotate/${queueItems[currentIndex - 1].id}`)}
          >
            <ChevronLeft className="h-4 w-4" /> Prev
          </Button>
          <Button
            size="sm"
            variant="outline"
            disabled={currentIndex < 0 || currentIndex + 1 >= queueItems.length}
            onClick={() => navigate(`/annotate/${queueItems[currentIndex + 1].id}`)}
          >
            Next <ChevronRight className="h-4 w-4" />
          </Button>
        </div>
      </div>

      {feedbackMsg && (
        <div className="rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-2 text-xs text-emerald-800">
          {feedbackMsg}
        </div>
      )}
      {feedbackErr && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-2 text-xs text-rose-700">
          {feedbackErr}
        </div>
      )}

      <div className="grid gap-5 lg:grid-cols-12">
        {/* Left: Clean Radiology Viewport */}
        <div className="lg:col-span-7">
          <MedicalImageCanvas
            imageId={detail.id}
            filename={detail.filename}
            hasHeatmap={detail.has_heatmap}
            regionProposals={detail.region_proposals}
            heightClass="h-[500px]"
          />
        </div>

        {/* Right: Active Learning Rationale + Verification Controls */}
        <div className="space-y-4 lg:col-span-5">
          {/* Active Learning Acquisition Scores & Rationale */}
          <Card className="p-4">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500">
              Active Learning Acquisition Telemetry
            </h3>
            {detail.selection_reason ? (
              <p className="mt-2 rounded-lg bg-sky-50 px-3 py-2 text-xs text-sky-900 border border-sky-100">
                {detail.selection_reason}
              </p>
            ) : (
              <p className="mt-2 text-xs text-slate-500">Initial seed or direct gallery annotation.</p>
            )}
            <div className="mt-3 grid grid-cols-4 gap-2 text-center text-xs">
              <div className="rounded-lg bg-slate-50 p-2">
                <span className="block text-[10px] text-slate-500">Uncertainty</span>
                <span className="font-mono font-bold text-sky-700">
                  {detail.uncertainty_score != null ? detail.uncertainty_score.toFixed(2) : '—'}
                </span>
              </div>
              <div className="rounded-lg bg-slate-50 p-2">
                <span className="block text-[10px] text-slate-500">Diversity</span>
                <span className="font-mono font-bold text-teal-700">
                  {detail.diversity_score != null ? detail.diversity_score.toFixed(2) : '—'}
                </span>
              </div>
              <div className="rounded-lg bg-slate-50 p-2">
                <span className="block text-[10px] text-slate-500">Committee</span>
                <span className="font-mono font-bold text-emerald-700">
                  {detail.qbc_score != null ? detail.qbc_score.toFixed(2) : '—'}
                </span>
              </div>
              <div className="rounded-lg bg-amber-50 p-2">
                <span className="block text-[10px] text-amber-800">Hybrid</span>
                <span className="font-mono font-bold text-amber-900">
                  {detail.hybrid_score != null ? detail.hybrid_score.toFixed(2) : '—'}
                </span>
              </div>
            </div>
          </Card>

          {/* Provisional AI Prediction */}
          {detail.ai_predicted_label_name && (
            <Card className="border-amber-200 bg-amber-50/40 p-4">
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-1.5 text-xs font-semibold text-amber-900">
                  <ShieldAlert className="h-4 w-4 text-amber-600" />
                  AI Proposal (Unverified)
                </span>
                <span className="rounded bg-amber-100 px-2 py-0.5 font-mono text-xs font-bold text-amber-900">
                  {((detail.ai_confidence ?? 0) * 100).toFixed(1)}% conf
                </span>
              </div>
              <div className="mt-2 flex items-center justify-between gap-2">
                <span className="text-base font-bold text-slate-900">
                  {detail.ai_predicted_label_name}
                </span>
                <Button
                  size="sm"
                  variant="success"
                  disabled={submitting}
                  onClick={() => submitAction('accept_ai')}
                >
                  <Check className="h-4 w-4" /> Accept AI (A)
                </Button>
              </div>
            </Card>
          )}

          {/* Doctor Classification Panel */}
          <Card className="p-4 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700">
                {detail.ai_predicted_label_name ? 'Correct or Select Verified Class' : 'Assign Verified Label'}
              </h3>
              <span className="text-[11px] text-slate-400">Keys 1–9</span>
            </div>

            <div className="grid grid-cols-2 gap-2">
              {activeProject.label_classes.map((cls, idx) => {
                const active = selectedClassId === cls.id;
                return (
                  <button
                    key={cls.id}
                    type="button"
                    onClick={() => setSelectedClassId(cls.id)}
                    className={`flex items-center justify-between rounded-lg border px-3 py-2 text-left text-xs font-semibold transition ${
                      active
                        ? 'border-medical-600 bg-medical-50 text-medical-900 ring-2 ring-medical-500/30'
                        : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                    }`}
                  >
                    <span className="flex items-center gap-2">
                      <span
                        className="h-2.5 w-2.5 rounded-full"
                        style={{ backgroundColor: cls.color_hex }}
                      />
                      {cls.name}
                    </span>
                    <kbd className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-500">
                      {idx + 1}
                    </kbd>
                  </button>
                );
              })}
            </div>

            <textarea
              rows={2}
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="Optional clinical findings / notes (avoid entering patient names or PHI)..."
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs focus:border-medical-500 focus:outline-none"
            />

            <div className="flex flex-wrap gap-2">
              <Button
                className="flex-1"
                disabled={submitting || !selectedClassId}
                onClick={() =>
                  submitAction(detail.ai_predicted_label_name ? 'correct_ai' : 'initial_label')
                }
              >
                <Edit3 className="h-3.5 w-3.5" />
                {detail.ai_predicted_label_name ? 'Submit Correction (Enter)' : 'Submit Verified Label (Enter)'}
              </Button>
              <Button
                variant="danger"
                disabled={submitting}
                onClick={() => submitAction('reject_ai')}
              >
                <XCircle className="h-3.5 w-3.5" /> Reject (R)
              </Button>
            </div>

            <div className="flex items-center gap-2 rounded-lg bg-slate-50 px-3 py-2 text-[11px] text-slate-500">
              <Keyboard className="h-3.5 w-3.5 shrink-0" />
              <span>Shortcuts: 1–9 select class · A accept AI · Enter submit · R reject · ←/→ navigate</span>
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}
