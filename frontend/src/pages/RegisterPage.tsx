import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { Activity, ArrowRight } from 'lucide-react';
import { useAuth } from '@/context/AuthContext';
import { Button } from '@/components/ui';
import type { RoleName } from '@/types';

export function RegisterPage() {
  const { register } = useAuth();
  const navigate = useNavigate();
  const [fullName, setFullName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [role, setRole] = useState<RoleName>('doctor');
  const [specialty, setSpecialty] = useState('Radiology');
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      const user = await register({
        email,
        full_name: fullName,
        password,
        role,
        specialty,
      });
      navigate(user.role === 'doctor' ? '/doctor' : '/admin');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Registration failed.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="relative flex min-h-screen items-center justify-center bg-navy-950 px-4 py-10">
      <div
        className="absolute inset-0 bg-cover bg-center opacity-15"
        style={{ backgroundImage: "url('/assets/medical/ct_liver_slice.png')" }}
      />
      <div className="absolute inset-0 bg-navy-950/85" />

      <div className="relative z-10 w-full max-w-md space-y-5">
        <div className="text-center">
          <Link to="/" className="inline-flex items-center gap-2.5 text-white">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-medical-500 to-teal-500">
              <Activity className="h-5 w-5" />
            </div>
            <span className="text-lg font-bold">MedAL Studio</span>
          </Link>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-white p-6 shadow-2xl">
          <h1 className="text-lg font-bold text-slate-900">Create Account</h1>
          <p className="mt-1 text-xs text-slate-500">
            Register as a Medical Annotator, ML Researcher, or Read-Only Reviewer.
          </p>

          {error && (
            <div className="mt-4 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
              {error}
            </div>
          )}

          <form onSubmit={handleSubmit} className="mt-4 space-y-3.5">
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-700">Full Name</label>
              <input
                type="text"
                required
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                placeholder="Dr. Priya Nair"
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-medical-500 focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-700">Email</label>
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="priya@hospital.org"
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-medical-500 focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-700">Password</label>
              <input
                type="password"
                required
                minLength={6}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Minimum 6 characters"
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-medical-500 focus:outline-none"
              />
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Role</label>
                <select
                  value={role}
                  onChange={(e) => setRole(e.target.value as RoleName)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-medical-500 focus:outline-none"
                >
                  <option value="doctor">Doctor / Annotator</option>
                  <option value="admin">Admin / Researcher</option>
                  <option value="viewer">Research Viewer</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Specialty</label>
                <input
                  type="text"
                  value={specialty}
                  onChange={(e) => setSpecialty(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-medical-500 focus:outline-none"
                />
              </div>
            </div>
            <Button type="submit" disabled={busy} className="w-full">
              {busy ? 'Creating Account...' : 'Create Account'} <ArrowRight className="h-4 w-4" />
            </Button>
          </form>

          <p className="mt-4 text-center text-xs text-slate-500">
            Already have an account?{' '}
            <Link to="/login" className="font-semibold text-medical-600 hover:underline">
              Sign in
            </Link>
          </p>
        </div>
      </div>
    </div>
  );
}
