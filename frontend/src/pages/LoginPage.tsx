import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { Activity, ArrowRight, Lock, Mail } from 'lucide-react';
import { useAuth } from '@/context/AuthContext';
import { Button, MedicalDisclaimerBanner } from '@/components/ui';

const DEMO_ACCOUNTS = [
  { label: 'Admin / Researcher', email: 'admin@medalstudio.org', pass: 'Admin@123' },
  { label: 'Doctor (Radiologist)', email: 'doctor@medalstudio.org', pass: 'Doctor@123' },
  { label: 'Doctor (Pathologist)', email: 'pathologist@medalstudio.org', pass: 'Doctor@123' },
  { label: 'Research Viewer', email: 'viewer@medalstudio.org', pass: 'Viewer@123' },
];

export function LoginPage() {
  const { login } = useAuth();
  const navigate = useNavigate();
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      const user = await login(email, password);
      navigate(user.role === 'doctor' ? '/doctor' : '/admin');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Sign in failed.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="relative flex min-h-screen items-center justify-center bg-navy-950 px-4 py-10">
      <div
        className="absolute inset-0 bg-cover bg-center opacity-15"
        style={{ backgroundImage: "url('/assets/medical/brain_mri_slice_3.png')" }}
      />
      <div className="absolute inset-0 bg-navy-950/85" />

      <div className="relative z-10 w-full max-w-md space-y-5">
        <div className="text-center">
          <Link to="/" className="inline-flex items-center gap-2.5 text-white">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-medical-500 to-teal-500">
              <Activity className="h-5 w-5" />
            </div>
            <div className="text-left">
              <span className="block text-lg font-bold">MedAL Studio</span>
              <span className="block text-xs text-teal-400">Active Learning Research Platform</span>
            </div>
          </Link>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-white p-6 shadow-2xl">
          <h1 className="text-lg font-bold text-slate-900">Sign in to your workspace</h1>
          <p className="mt-1 text-xs text-slate-500">
            Access medical dataset pipelines, model training, or the doctor annotation console.
          </p>

          {error && (
            <div className="mt-4 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
              {error}
            </div>
          )}

          <form onSubmit={handleSubmit} className="mt-5 space-y-4">
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-700">Email</label>
              <div className="relative">
                <Mail className="absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="doctor@medalstudio.org"
                  className="w-full rounded-lg border border-slate-300 py-2 pl-9 pr-3 text-sm focus:border-medical-500 focus:outline-none"
                />
              </div>
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-700">Password</label>
              <div className="relative">
                <Lock className="absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
                <input
                  type="password"
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••"
                  className="w-full rounded-lg border border-slate-300 py-2 pl-9 pr-3 text-sm focus:border-medical-500 focus:outline-none"
                />
              </div>
            </div>
            <Button type="submit" disabled={busy} className="w-full">
              {busy ? 'Signing in...' : 'Sign In'} <ArrowRight className="h-4 w-4" />
            </Button>
          </form>

          <div className="mt-5 border-t border-slate-100 pt-4">
            <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
              Quick Demo Credentials
            </p>
            <div className="grid grid-cols-2 gap-2">
              {DEMO_ACCOUNTS.map((acc) => (
                <button
                  key={acc.email}
                  type="button"
                  onClick={() => {
                    setEmail(acc.email);
                    setPassword(acc.pass);
                  }}
                  className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-2 text-left text-[11px] hover:border-medical-500 hover:bg-medical-50"
                >
                  <span className="block font-semibold text-slate-800">{acc.label}</span>
                  <span className="block truncate text-slate-500">{acc.email}</span>
                </button>
              ))}
            </div>
          </div>

          <p className="mt-4 text-center text-xs text-slate-500">
            New researcher or clinician?{' '}
            <Link to="/register" className="font-semibold text-medical-600 hover:underline">
              Create an account
            </Link>
          </p>
        </div>

        <MedicalDisclaimerBanner />
      </div>
    </div>
  );
}
