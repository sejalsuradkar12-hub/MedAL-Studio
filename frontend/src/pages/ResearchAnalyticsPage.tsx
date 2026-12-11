import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { Download } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { apiRequest, getToken } from '@/services/api';
import { useProjectContext } from '@/context/ProjectContext';
import { Button, Card, CardHeader, EmptyState, LoadingSpinner } from '@/components/ui';
import type { CostReport } from '@/types';

interface AnalyticsOverview {
  project_id: number;
  has_experiments_or_models: boolean;
  learning_curves: Array<{
    version_tag: string;
    backbone: string;
    training_samples: number;
    val_accuracy: number | null;
    val_macro_f1: number | null;
    val_auroc: number | null;
    test_accuracy: number | null;
    test_macro_f1: number | null;
    test_auroc: number | null;
  }>;
  workload_by_round: Array<{
    round_number: number;
    round_type: string;
    strategy: string;
    selected_count: number;
    completed_count: number;
  }>;
  score_distribution: Array<{
    bucket: string;
    uncertainty: number;
    diversity: number;
    qbc: number;
    hybrid: number;
  }>;
  verified_class_distribution: Array<{ class_name: string; count: number }>;
  status_distribution: Array<{ status: string; count: number }>;
  cost_report: CostReport;
}

export function ResearchAnalyticsPage() {
  const { activeProject, activeProjectId } = useProjectContext();

  const { data, isLoading } = useQuery<AnalyticsOverview>({
    queryKey: ['research-analytics', activeProjectId],
    queryFn: () => apiRequest<AnalyticsOverview>(`/projects/${activeProjectId}/analytics/overview`),
    enabled: !!activeProjectId,
  });

  if (!activeProject) {
    return <EmptyState title="No Active Project" description="Select a project to inspect analytics." />;
  }

  if (isLoading || !data) return <LoadingSpinner />;

  const downloadReport = (fmt: 'csv' | 'json') => {
    const token = getToken();
    fetch(`/api/v1/projects/${activeProject.id}/analytics/export?fmt=${fmt}`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    })
      .then((res) => res.blob())
      .then((blob) => {
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `medal_project_${activeProject.id}_report.${fmt}`;
        a.click();
        URL.revokeObjectURL(url);
      });
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Research & Evaluation Analytics</h1>
          <p className="text-xs text-slate-500">
            Real experimental metrics across Active Learning iterations. No synthetic or fabricated numbers are displayed before training runs complete.
          </p>
        </div>
        <div className="flex gap-2">
          <Button size="sm" variant="outline" onClick={() => downloadReport('csv')}>
            <Download className="h-3.5 w-3.5" /> Export CSV
          </Button>
          <Button size="sm" variant="outline" onClick={() => downloadReport('json')}>
            <Download className="h-3.5 w-3.5" /> Export JSON
          </Button>
        </div>
      </div>

      {!data.has_experiments_or_models ? (
        <EmptyState
          title="Awaiting First Model Training Run"
          description="Annotate your initial 20% seed pool and train V1 to generate real Accuracy, F1-score, AUROC, and calibration curves."
        />
      ) : (
        <div className="grid gap-6 lg:grid-cols-2">
          <Card>
            <CardHeader
              title="Accuracy & Macro F1 vs Verified Annotation Budget"
              subtitle="Measured across model versions V1, V2, V3..."
            />
            <div className="h-72 p-4">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={data.learning_curves}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="training_samples" tick={{ fontSize: 11 }} label={{ value: 'Verified Scans', position: 'insideBottom', offset: -2, fontSize: 11 }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  <Line type="monotone" dataKey="val_accuracy" name="Val Accuracy" stroke="#0284c7" strokeWidth={2} />
                  <Line type="monotone" dataKey="val_macro_f1" name="Val Macro F1" stroke="#14b8a6" strokeWidth={2} />
                  <Line type="monotone" dataKey="test_accuracy" name="Test Accuracy" stroke="#6366f1" strokeWidth={2} />
                  <Line type="monotone" dataKey="test_macro_f1" name="Test Macro F1" stroke="#10b981" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </Card>

          <Card>
            <CardHeader
              title="Doctor Workload by Active Learning Iteration"
              subtitle="Selected query batch size vs completed human verifications"
            />
            <div className="h-72 p-4">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data.workload_by_round}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="round_number" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="selected_count" name="Queued Batch" fill="#0284c7" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="completed_count" name="Doctor Verified" fill="#10b981" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>

          <Card>
            <CardHeader
              title="Acquisition Score Distribution (Latest Query Round)"
              subtitle="Histogram of normalized Uncertainty, Diversity, QBC & Hybrid scores"
            />
            <div className="h-72 p-4">
              {data.score_distribution.length === 0 ? (
                <div className="flex h-full items-center justify-center text-xs text-slate-400">
                  Run an Active Learning query round to inspect score distributions.
                </div>
              ) : (
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={data.score_distribution}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="bucket" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="uncertainty" name="Uncertainty" fill="#0284c7" />
                    <Bar dataKey="diversity" name="Diversity" fill="#14b8a6" />
                    <Bar dataKey="qbc" name="QBC" fill="#8b5cf6" />
                    <Bar dataKey="hybrid" name="Hybrid" fill="#f59e0b" />
                  </BarChart>
                </ResponsiveContainer>
              )}
            </div>
          </Card>

          <Card>
            <CardHeader
              title="Verified Class Distribution"
              subtitle="Check for clinical class imbalance in verified labels"
            />
            <div className="h-72 p-4">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data.verified_class_distribution}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="class_name" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="count" name="Verified Scans" fill="#0d9488" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>
        </div>
      )}
    </div>
  );
}
