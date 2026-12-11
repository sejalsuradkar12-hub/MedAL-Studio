import React, { useState } from 'react';
import { NavLink, useNavigate } from 'react-router-dom';
import {
  Activity,
  BarChart3,
  Brain,
  Calculator,
  ClipboardCheck,
  Database,
  Eye,
  FolderKanban,
  GitCompare,
  History,
  Image as ImageIcon,
  Layers,
  LayoutDashboard,
  LogOut,
  Menu,
  Settings,
  Sliders,
  Stethoscope,
  Users,
  X,
} from 'lucide-react';
import { useAuth } from '@/context/AuthContext';
import { useProjectContext } from '@/context/ProjectContext';
import { MedicalDisclaimerBanner, cn } from '@/components/ui';

interface NavItem {
  to: string;
  label: string;
  icon: React.ReactNode;
  roles?: string[];
}

const NAV_ITEMS: NavItem[] = [
  { to: '/admin', label: 'Admin Dashboard', icon: <LayoutDashboard className="h-4 w-4" />, roles: ['admin', 'viewer'] },
  { to: '/doctor', label: 'Doctor Dashboard', icon: <Stethoscope className="h-4 w-4" />, roles: ['doctor', 'admin'] },
  { to: '/projects', label: 'Projects', icon: <FolderKanban className="h-4 w-4" /> },
  { to: '/datasets', label: 'Datasets & Splits', icon: <Database className="h-4 w-4" />, roles: ['admin', 'viewer'] },
  { to: '/gallery', label: 'Image Gallery', icon: <ImageIcon className="h-4 w-4" /> },
  { to: '/review-queue', label: 'AL Review Queue', icon: <ClipboardCheck className="h-4 w-4" /> },
  { to: '/annotate', label: 'Annotation Workspace', icon: <Eye className="h-4 w-4" />, roles: ['doctor', 'admin'] },
  { to: '/history', label: 'Annotation History', icon: <History className="h-4 w-4" /> },
  { to: '/active-learning', label: 'AL Configuration', icon: <Sliders className="h-4 w-4" />, roles: ['admin'] },
  { to: '/training', label: 'Model Training', icon: <Brain className="h-4 w-4" />, roles: ['admin'] },
  { to: '/models', label: 'Model Versions', icon: <Layers className="h-4 w-4" /> },
  { to: '/analytics', label: 'Research Analytics', icon: <BarChart3 className="h-4 w-4" /> },
  { to: '/experiments', label: 'Strategy Comparison', icon: <GitCompare className="h-4 w-4" /> },
  { to: '/cost-calculator', label: 'Cost Calculator', icon: <Calculator className="h-4 w-4" /> },
  { to: '/users', label: 'User Management', icon: <Users className="h-4 w-4" />, roles: ['admin'] },
  { to: '/settings', label: 'Profile & Settings', icon: <Settings className="h-4 w-4" /> },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const { user, logout } = useAuth();
  const { projects, activeProjectId, setActiveProjectId } = useProjectContext();
  const [mobileOpen, setMobileOpen] = useState(false);
  const navigate = useNavigate();

  const visibleItems = NAV_ITEMS.filter(
    (item) => !item.roles || (user && item.roles.includes(user.role))
  );

  const handleLogout = async () => {
    await logout();
    navigate('/login');
  };

  const sidebarBody = (
    <div className="flex h-full flex-col bg-navy-950 text-slate-200">
      <div className="flex items-center justify-between border-b border-slate-800/80 px-4 py-4">
        <NavLink to="/" className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-medical-500 to-teal-500 text-white shadow">
            <Activity className="h-4 w-4" />
          </div>
          <div>
            <span className="block text-sm font-bold tracking-tight text-white">MedAL Studio</span>
            <span className="block text-[10px] text-teal-400">Active Learning Imaging</span>
          </div>
        </NavLink>
        <button className="lg:hidden text-slate-400" onClick={() => setMobileOpen(false)}>
          <X className="h-5 w-5" />
        </button>
      </div>

      <div className="border-b border-slate-800/80 px-3 py-3">
        <label className="mb-1 block text-[10px] font-semibold uppercase tracking-wider text-slate-400">
          Active Project
        </label>
        <select
          value={activeProjectId ?? ''}
          onChange={(e) => setActiveProjectId(e.target.value ? Number(e.target.value) : null)}
          className="w-full rounded-lg border border-slate-700 bg-navy-900 px-2.5 py-1.5 text-xs text-slate-100 focus:border-medical-500 focus:outline-none"
        >
          {projects.length === 0 && <option value="">No projects yet</option>}
          {projects.map((p) => (
            <option key={p.id} value={p.id}>
              {p.name} ({p.modality})
            </option>
          ))}
        </select>
      </div>

      <nav className="flex-1 space-y-0.5 overflow-y-auto px-2.5 py-3">
        {visibleItems.map((item) => (
          <NavLink
            key={item.to}
            to={item.to}
            onClick={() => setMobileOpen(false)}
            className={({ isActive }) =>
              cn(
                'flex items-center gap-2.5 rounded-lg px-3 py-2 text-xs font-medium transition-colors',
                isActive
                  ? 'bg-medical-600/20 text-sky-300 border border-medical-500/30'
                  : 'text-slate-300 hover:bg-navy-800 hover:text-white'
              )
            }
          >
            {item.icon}
            <span>{item.label}</span>
          </NavLink>
        ))}
      </nav>

      {user && (
        <div className="border-t border-slate-800/80 p-3">
          <div className="mb-2 flex items-center justify-between gap-2">
            <div className="min-w-0">
              <p className="truncate text-xs font-semibold text-white">{user.full_name}</p>
              <p className="truncate text-[11px] text-slate-400">{user.email}</p>
            </div>
            <span className="rounded-md bg-teal-500/20 px-2 py-0.5 text-[10px] font-semibold uppercase text-teal-300">
              {user.role}
            </span>
          </div>
          <button
            onClick={handleLogout}
            className="flex w-full items-center justify-center gap-2 rounded-lg border border-slate-700 bg-navy-900 px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-navy-800 hover:text-white"
          >
            <LogOut className="h-3.5 w-3.5" />
            Sign Out
          </button>
        </div>
      )}
    </div>
  );

  return (
    <div className="flex min-h-screen bg-slate-50">
      <aside className="hidden w-64 shrink-0 lg:block">{sidebarBody}</aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="w-64">{sidebarBody}</div>
          <div className="flex-1 bg-black/50" onClick={() => setMobileOpen(false)} />
        </div>
      )}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex items-center justify-between gap-3 border-b border-slate-200 bg-white/90 px-4 py-2.5 backdrop-blur">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-slate-200 p-1.5 text-slate-600 lg:hidden"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="hidden sm:block">
              <MedicalDisclaimerBanner />
            </div>
          </div>
          <div className="flex items-center gap-2 text-xs text-slate-500">
            <span className="hidden md:inline">Adaptive Multi-Strategy AL Platform</span>
          </div>
        </header>

        <main className="flex-1 p-4 md:p-6 clinical-grid-bg">{children}</main>
      </div>
    </div>
  );
}
