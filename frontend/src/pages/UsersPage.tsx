import React from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { ShieldCheck, Users } from 'lucide-react';
import { apiRequest } from '@/services/api';
import { Button, Card, CardHeader, LoadingSpinner } from '@/components/ui';
import type { User } from '@/types';

export function UsersPage() {
  const queryClient = useQueryClient();

  const { data: users = [], isLoading } = useQuery<User[]>({
    queryKey: ['admin-users'],
    queryFn: () => apiRequest<User[]>('/auth/users'),
  });

  const { data: auditLogs = [] } = useQuery<
    Array<{
      id: number;
      user_id: number | null;
      action: string;
      resource_type: string;
      resource_id: string;
      created_at: string;
    }>
  >({
    queryKey: ['audit-logs'],
    queryFn: () => apiRequest('/audit-logs?limit=25'),
  });

  const toggleActive = async (u: User) => {
    await apiRequest(`/auth/users/${u.id}`, {
      method: 'PATCH',
      body: JSON.stringify({ is_active: !u.is_active }),
    });
    await queryClient.invalidateQueries({ queryKey: ['admin-users'] });
  };

  const changeRole = async (u: User, role: string) => {
    await apiRequest(`/auth/users/${u.id}`, {
      method: 'PATCH',
      body: JSON.stringify({ role }),
    });
    await queryClient.invalidateQueries({ queryKey: ['admin-users'] });
  };

  if (isLoading) return <LoadingSpinner />;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-slate-900">User Management & Security Audit</h1>
        <p className="text-xs text-slate-500">
          Manage Administrators/Researchers, Doctors/Annotators, and Read-Only Research Viewers.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-12">
        <Card className="lg:col-span-7 overflow-hidden">
          <CardHeader title="Registered Accounts" subtitle={`${users.length} account(s)`} />
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-[11px] uppercase text-slate-500">
                <tr>
                  <th className="px-4 py-3">User</th>
                  <th className="px-4 py-3">Role</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {users.map((u) => (
                  <tr key={u.id}>
                    <td className="px-4 py-3">
                      <span className="block font-semibold text-slate-900">{u.full_name}</span>
                      <span className="text-[11px] text-slate-500">{u.email}</span>
                    </td>
                    <td className="px-4 py-3">
                      <select
                        value={u.role}
                        onChange={(e) => changeRole(u, e.target.value)}
                        className="rounded border border-slate-300 px-2 py-1 text-xs"
                      >
                        <option value="admin">admin</option>
                        <option value="doctor">doctor</option>
                        <option value="viewer">viewer</option>
                      </select>
                    </td>
                    <td className="px-4 py-3">
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                          u.is_active ? 'bg-emerald-50 text-emerald-700' : 'bg-rose-50 text-rose-700'
                        }`}
                      >
                        {u.is_active ? 'Active' : 'Disabled'}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-right">
                      <Button size="sm" variant="outline" onClick={() => toggleActive(u)}>
                        {u.is_active ? 'Disable' : 'Enable'}
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <Card className="lg:col-span-5">
          <CardHeader
            title="Recent Security & Workflow Audit Log"
            action={<ShieldCheck className="h-4 w-4 text-teal-600" />}
          />
          <div className="max-h-96 divide-y divide-slate-100 overflow-y-auto p-4 text-xs">
            {auditLogs.map((log) => (
              <div key={log.id} className="py-2">
                <div className="flex justify-between font-semibold text-slate-800">
                  <span>{log.action}</span>
                  <span className="font-mono text-[10px] text-slate-400">
                    {log.resource_type}#{log.resource_id}
                  </span>
                </div>
                <p className="text-[10px] text-slate-400">{new Date(log.created_at).toLocaleString()}</p>
              </div>
            ))}
          </div>
        </Card>
      </div>
    </div>
  );
}
