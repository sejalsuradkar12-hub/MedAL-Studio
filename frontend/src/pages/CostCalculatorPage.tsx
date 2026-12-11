import React, { useEffect, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Calculator, IndianRupee } from 'lucide-react';
import { apiRequest } from '@/services/api';
import { useProjectContext } from '@/context/ProjectContext';
import { Button, Card, CardHeader, EmptyState, LoadingSpinner, StatCard } from '@/components/ui';
import type { CostReport } from '@/types';

export function CostCalculatorPage() {
  const { activeProject, activeProjectId } = useProjectContext();
  const [hourlyRate, setHourlyRate] = useState(2500);
  const [manualSec, setManualSec] = useState(45);
  const [computeRate, setComputeRate] = useState(120);
  const [customReport, setCustomReport] = useState<CostReport | null>(null);

  const { data: baseReport, isLoading } = useQuery<CostReport>({
    queryKey: ['cost-report', activeProjectId],
    queryFn: () => apiRequest<CostReport>(`/projects/${activeProjectId}/analytics/cost`),
    enabled: !!activeProjectId,
  });

  useEffect(() => {
    if (!activeProject) return;
    setHourlyRate(activeProject.doctor_hourly_rate_inr);
    setManualSec(activeProject.assumed_manual_sec_per_img);
    setComputeRate(activeProject.compute_cost_per_hour_inr);
    setCustomReport(null);
  }, [activeProject]);

  const recalculate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeProjectId) return;
    const res = await apiRequest<CostReport>(`/projects/${activeProjectId}/analytics/cost/estimate`, {
      method: 'POST',
      body: JSON.stringify({
        doctor_hourly_rate_inr: hourlyRate,
        assumed_manual_sec_per_img: manualSec,
        compute_cost_per_hour_inr: computeRate,
      }),
    });
    setCustomReport(res);
  };

  if (!activeProject) {
    return <EmptyState title="No Active Project" description="Select a project to inspect cost savings." />;
  }
  if (isLoading || !baseReport) return <LoadingSpinner />;

  const rep = customReport || baseReport;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-slate-900">Annotation Cost & Savings Calculator ({rep.currency})</h1>
        <p className="text-xs text-slate-500">
          Transparent comparison separating <strong>measured doctor annotation & compute time</strong> from <strong>configured manual baseline assumptions</strong>.
        </p>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Manual 100% Baseline"
          value={`₹${rep.baseline_manual_cost.toLocaleString('en-IN')}`}
          subtext={`${rep.baseline_manual_hours} hrs assumed for ${rep.total_eligible_images} scans`}
          icon={<IndianRupee className="h-5 w-5" />}
          accent="navy"
        />
        <StatCard
          label="Actual System Cost"
          value={`₹${rep.total_actual_cost.toLocaleString('en-IN')}`}
          subtext={`Doctor ₹${rep.actual_doctor_cost} + Compute ₹${rep.actual_compute_cost}`}
          icon={<Calculator className="h-5 w-5" />}
          accent="blue"
        />
        <StatCard
          label="Estimated Savings"
          value={`₹${rep.estimated_cost_savings.toLocaleString('en-IN')}`}
          subtext={`${rep.estimated_cost_savings_percent}% reduction vs full manual`}
          icon={<IndianRupee className="h-5 w-5" />}
          accent="emerald"
        />
        <StatCard
          label="Labeling Effort Reduced"
          value={`${rep.labeling_effort_reduction_percent}%`}
          subtext={`${rep.doctor_annotated_images}/${rep.total_eligible_images} manually verified`}
          accent="teal"
        />
      </div>

      <div className="grid gap-6 lg:grid-cols-12">
        <Card className="lg:col-span-5">
          <CardHeader title="Configurable Cost Assumptions (INR)" />
          <form onSubmit={recalculate} className="space-y-4 p-5 text-xs">
            <div>
              <label className="mb-1 block font-medium text-slate-700">
                Doctor Hourly Rate ({rep.currency}/hr)
              </label>
              <input
                type="number"
                min={1}
                value={hourlyRate}
                onChange={(e) => setHourlyRate(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              />
            </div>
            <div>
              <label className="mb-1 block font-medium text-slate-700">
                Assumed Manual Time per Scan (seconds)
              </label>
              <input
                type="number"
                min={1}
                value={manualSec}
                onChange={(e) => setManualSec(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              />
            </div>
            <div>
              <label className="mb-1 block font-medium text-slate-700">
                Compute Cost Rate ({rep.currency}/hr)
              </label>
              <input
                type="number"
                min={0}
                value={computeRate}
                onChange={(e) => setComputeRate(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              />
            </div>
            <Button type="submit" className="w-full">Recalculate Cost Scenario</Button>
          </form>
        </Card>

        <Card className="lg:col-span-7">
          <CardHeader
            title="Measured Telemetry vs Baseline Formula"
            subtitle={`Measurement basis: ${rep.time_measurement_basis}`}
          />
          <div className="space-y-3 p-5 text-xs text-slate-700">
            <div className="flex justify-between border-b border-slate-100 pb-2">
              <span>Measured Total Doctor Annotation Time</span>
              <span className="font-mono font-semibold">{rep.measured_annotation_seconds}s</span>
            </div>
            <div className="flex justify-between border-b border-slate-100 pb-2">
              <span>Average Time per Verified Image</span>
              <span className="font-mono font-semibold">{rep.avg_annotation_seconds_per_image}s</span>
            </div>
            <div className="flex justify-between border-b border-slate-100 pb-2">
              <span>AI Predictions Accepted Without Correction</span>
              <span className="font-mono font-semibold">{rep.ai_accepted_images}</span>
            </div>
            <div className="flex justify-between border-b border-slate-100 pb-2">
              <span>AI Predictions Corrected by Doctor</span>
              <span className="font-mono font-semibold">{rep.doctor_corrected_images}</span>
            </div>
            <div className="rounded-lg bg-slate-50 p-3 font-mono text-[11px] text-slate-600">
              Manual Baseline = Total Eligible Scans × Assumed Sec/Scan ÷ 3600 × Hourly Rate
            </div>
          </div>
        </Card>
      </div>
    </div>
  );
}
