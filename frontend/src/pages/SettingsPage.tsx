import React from 'react';
import { Keyboard, ShieldAlert, User as UserIcon } from 'lucide-react';
import { useAuth } from '@/context/AuthContext';
import { Card, CardHeader, MedicalDisclaimerBanner } from '@/components/ui';

export function SettingsPage() {
  const { user } = useAuth();

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-slate-900">Profile, Shortcuts & Governance</h1>
        <p className="text-xs text-slate-500">
          Account metadata, annotation workspace keyboard shortcuts, and medical research compliance boundaries.
        </p>
      </div>

      <MedicalDisclaimerBanner />

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader title="Account Profile" action={<UserIcon className="h-4 w-4 text-medical-600" />} />
          <div className="space-y-3 p-5 text-xs">
            <div className="flex justify-between border-b border-slate-100 pb-2">
              <span className="text-slate-500">Full Name</span>
              <span className="font-semibold text-slate-900">{user?.full_name}</span>
            </div>
            <div className="flex justify-between border-b border-slate-100 pb-2">
              <span className="text-slate-500">Email</span>
              <span className="font-semibold text-slate-900">{user?.email}</span>
            </div>
            <div className="flex justify-between border-b border-slate-100 pb-2">
              <span className="text-slate-500">Role</span>
              <span className="rounded bg-medical-50 px-2 py-0.5 font-semibold uppercase text-medical-700">
                {user?.role}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Specialty</span>
              <span className="font-semibold text-slate-900">{user?.specialty || 'General Medical AI'}</span>
            </div>
          </div>
        </Card>

        <Card>
          <CardHeader
            title="Annotation Workspace Keyboard Shortcuts"
            action={<Keyboard className="h-4 w-4 text-teal-600" />}
          />
          <div className="grid grid-cols-2 gap-2.5 p-5 text-xs">
            {[
              ['1 – 9', 'Select target diagnostic class'],
              ['A', 'Accept provisional AI prediction'],
              ['Enter', 'Submit selected label / correction'],
              ['R', 'Reject scan / prediction'],
              ['← / →', 'Navigate queue items'],
              ['Scroll / Drag', 'Zoom & pan medical scan'],
            ].map(([k, desc]) => (
              <div key={k} className="rounded-lg border border-slate-200 p-2.5">
                <kbd className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] font-bold">
                  {k}
                </kbd>
                <p className="mt-1 text-slate-600">{desc}</p>
              </div>
            ))}
          </div>
        </Card>
      </div>

      <Card>
        <CardHeader
          title="Sample Medical Asset Attribution & Regulatory Scope"
          action={<ShieldAlert className="h-4 w-4 text-amber-600" />}
        />
        <div className="space-y-2 p-5 text-xs text-slate-600">
          <p>
            <strong>Non-Diagnostic Scope:</strong> MedAL Studio is built for research, dataset curation, and Active Learning experimentation. It does not claim HIPAA, GDPR, FDA, or CE regulatory certification without an independent compliance assessment.
          </p>
          <p>
            <strong>Sample Datasets:</strong> Local visual & benchmark archives use de-identified MedMNIST v2 (PneumoniaMNIST & OrganAMNIST, CC BY 4.0) and scikit-image Shepp-Logan scientific phantom slices. No patient-identifiable metadata is logged or stored.
          </p>
        </div>
      </Card>
    </div>
  );
}
