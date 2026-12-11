import React from 'react';
import { clsx } from 'clsx';
import { twMerge } from 'tailwind-merge';
import { AlertTriangle, Loader2, ShieldAlert } from 'lucide-react';

export function cn(...inputs: unknown[]) {
  return twMerge(clsx(inputs));
}

export function Card({
  children,
  className,
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      className={cn(
        'rounded-xl border border-slate-200/80 bg-white shadow-sm',
        className
      )}
    >
      {children}
    </div>
  );
}

export function CardHeader({
  title,
  subtitle,
  action,
}: {
  title: string;
  subtitle?: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 px-5 py-4">
      <div>
        <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        {subtitle && <p className="mt-0.5 text-xs text-slate-500">{subtitle}</p>}
      </div>
      {action}
    </div>
  );
}

export function Button({
  variant = 'primary',
  size = 'md',
  className,
  children,
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: 'primary' | 'secondary' | 'outline' | 'danger' | 'success' | 'ghost';
  size?: 'sm' | 'md' | 'lg';
}) {
  const variants = {
    primary: 'bg-medical-600 text-white hover:bg-medical-700 shadow-sm',
    secondary: 'bg-teal-600 text-white hover:bg-teal-700 shadow-sm',
    outline: 'border border-slate-300 bg-white text-slate-700 hover:bg-slate-50',
    danger: 'bg-rose-600 text-white hover:bg-rose-700 shadow-sm',
    success: 'bg-emerald-600 text-white hover:bg-emerald-700 shadow-sm',
    ghost: 'text-slate-600 hover:bg-slate-100 hover:text-slate-900',
  };
  const sizes = {
    sm: 'px-3 py-1.5 text-xs',
    md: 'px-4 py-2 text-sm',
    lg: 'px-5 py-2.5 text-sm',
  };

  return (
    <button
      className={cn(
        'inline-flex items-center justify-center gap-2 rounded-lg font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50',
        variants[variant],
        sizes[size],
        className
      )}
      {...props}
    >
      {children}
    </button>
  );
}

export function StatusBadge({ status }: { status: string }) {
  const styles: Record<string, string> = {
    doctor_verified: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    doctor_corrected: 'bg-teal-50 text-teal-700 border-teal-200',
    ai_predicted: 'bg-amber-50 text-amber-800 border-amber-200',
    provisional_unverified: 'bg-amber-50 text-amber-800 border-amber-200',
    awaiting_review: 'bg-sky-50 text-sky-700 border-sky-200',
    awaiting_initial_label: 'bg-indigo-50 text-indigo-700 border-indigo-200',
    unlabeled: 'bg-slate-100 text-slate-600 border-slate-200',
    rejected: 'bg-rose-50 text-rose-700 border-rose-200',
    pseudo_label: 'bg-violet-50 text-violet-700 border-violet-200',
    propagated_unverified: 'bg-fuchsia-50 text-fuchsia-700 border-fuchsia-200',
    completed: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    running: 'bg-sky-50 text-sky-700 border-sky-200',
    failed: 'bg-rose-50 text-rose-700 border-rose-200',
  };
  const labels: Record<string, string> = {
    doctor_verified: 'Doctor Verified',
    doctor_corrected: 'Doctor Corrected',
    ai_predicted: 'AI Provisional (Unverified)',
    provisional_unverified: 'AI Provisional (Unverified)',
    awaiting_review: 'Awaiting Active Review',
    awaiting_initial_label: 'Initial 20% Seed Queue',
    unlabeled: 'Unlabeled Pool',
    rejected: 'Rejected by Doctor',
    pseudo_label: 'Pseudo-Label (Unverified)',
    propagated_unverified: 'Graph Propagated (Unverified)',
  };

  return (
    <span
      className={cn(
        'inline-flex items-center rounded-full border px-2.5 py-0.5 text-[11px] font-medium',
        styles[status] || 'bg-slate-100 text-slate-700 border-slate-200'
      )}
    >
      {labels[status] || status.replace(/_/g, ' ')}
    </span>
  );
}

export function StatCard({
  label,
  value,
  subtext,
  icon,
  accent = 'blue',
}: {
  label: string;
  value: string | number;
  subtext?: string;
  icon?: React.ReactNode;
  accent?: 'blue' | 'teal' | 'emerald' | 'amber' | 'navy';
}) {
  const accents = {
    blue: 'border-l-medical-500',
    teal: 'border-l-teal-500',
    emerald: 'border-l-emerald-500',
    amber: 'border-l-amber-500',
    navy: 'border-l-navy-700',
  };
  return (
    <Card className={cn('border-l-4 p-4', accents[accent])}>
      <div className="flex items-start justify-between gap-2">
        <div>
          <p className="text-xs font-medium uppercase tracking-wide text-slate-500">{label}</p>
          <p className="mt-1.5 text-2xl font-bold tracking-tight text-slate-900">{value}</p>
          {subtext && <p className="mt-1 text-xs text-slate-500">{subtext}</p>}
        </div>
        {icon && (
          <div className="rounded-lg bg-slate-100 p-2 text-medical-600">{icon}</div>
        )}
      </div>
    </Card>
  );
}

export function LoadingSpinner({ label = 'Loading clinical data...' }: { label?: string }) {
  return (
    <div className="flex flex-col items-center justify-center gap-3 py-12 text-slate-500">
      <Loader2 className="h-7 w-7 animate-spin text-medical-600" />
      <p className="text-sm">{label}</p>
    </div>
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-white/70 px-6 py-12 text-center">
      <AlertTriangle className="mb-3 h-8 w-8 text-slate-400" />
      <h4 className="text-sm font-semibold text-slate-800">{title}</h4>
      <p className="mt-1 max-w-md text-xs text-slate-500">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function MedicalDisclaimerBanner() {
  return (
    <div className="flex items-center gap-2 rounded-lg border border-amber-200 bg-amber-50/90 px-3.5 py-2 text-xs text-amber-900">
      <ShieldAlert className="h-4 w-4 shrink-0 text-amber-600" />
      <span>
        <strong>Research & Annotation Tool Only:</strong> Not an independently validated clinical diagnostic system. Unverified AI predictions carry provisional status until verified by a qualified medical expert.
      </span>
    </div>
  );
}
