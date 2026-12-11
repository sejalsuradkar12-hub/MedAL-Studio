import React, { createContext, useContext, useEffect, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { apiRequest } from '@/services/api';
import { useAuth } from '@/context/AuthContext';
import type { Project } from '@/types';

interface ProjectContextValue {
  projects: Project[];
  activeProject: Project | null;
  activeProjectId: number | null;
  setActiveProjectId: (id: number | null) => void;
  refreshProjects: () => Promise<void>;
  isLoading: boolean;
}

const ProjectContext = createContext<ProjectContextValue | null>(null);

export function ProjectProvider({ children }: { children: React.ReactNode }) {
  const { user } = useAuth();
  const queryClient = useQueryClient();
  const [activeProjectId, setActiveProjectIdState] = useState<number | null>(() => {
    const saved = localStorage.getItem('medal_active_project');
    return saved ? Number(saved) : null;
  });

  const { data: projects = [], isLoading } = useQuery<Project[]>({
    queryKey: ['projects', user?.id],
    queryFn: () => apiRequest<Project[]>('/projects'),
    enabled: !!user,
  });

  useEffect(() => {
    if (projects.length > 0 && (!activeProjectId || !projects.some((p) => p.id === activeProjectId))) {
      const firstId = projects[0].id;
      setActiveProjectIdState(firstId);
      localStorage.setItem('medal_active_project', String(firstId));
    }
  }, [projects, activeProjectId]);

  const setActiveProjectId = (id: number | null) => {
    setActiveProjectIdState(id);
    if (id !== null) {
      localStorage.setItem('medal_active_project', String(id));
    } else {
      localStorage.removeItem('medal_active_project');
    }
  };

  const refreshProjects = async () => {
    await queryClient.invalidateQueries({ queryKey: ['projects'] });
  };

  const activeProject = projects.find((p) => p.id === activeProjectId) || null;

  return (
    <ProjectContext.Provider
      value={{
        projects,
        activeProject,
        activeProjectId,
        setActiveProjectId,
        refreshProjects,
        isLoading,
      }}
    >
      {children}
    </ProjectContext.Provider>
  );
}

export function useProjectContext(): ProjectContextValue {
  const ctx = useContext(ProjectContext);
  if (!ctx) throw new Error('useProjectContext must be used inside ProjectProvider');
  return ctx;
}
