import React from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { AuthProvider, useAuth } from '@/context/AuthContext';
import { ProjectProvider } from '@/context/ProjectContext';
import { AppShell } from '@/components/AppShell';
import { LoadingSpinner } from '@/components/ui';

import { LandingPage } from '@/pages/LandingPage';
import { LoginPage } from '@/pages/LoginPage';
import { RegisterPage } from '@/pages/RegisterPage';
import { AdminDashboardPage } from '@/pages/AdminDashboardPage';
import { DoctorDashboardPage } from '@/pages/DoctorDashboardPage';
import { ProjectsPage } from '@/pages/ProjectsPage';
import { DatasetsPage } from '@/pages/DatasetsPage';
import { GalleryPage } from '@/pages/GalleryPage';
import { ImageViewerPage } from '@/pages/ImageViewerPage';
import { AnnotationWorkspacePage } from '@/pages/AnnotationWorkspacePage';
import { ActiveLearningConfigPage } from '@/pages/ActiveLearningConfigPage';
import { ModelTrainingPage } from '@/pages/ModelTrainingPage';
import { ModelVersionsPage } from '@/pages/ModelVersionsPage';
import { ReviewQueuePage } from '@/pages/ReviewQueuePage';
import { AnnotationHistoryPage } from '@/pages/AnnotationHistoryPage';
import { ResearchAnalyticsPage } from '@/pages/ResearchAnalyticsPage';
import { ExperimentsPage } from '@/pages/ExperimentsPage';
import { CostCalculatorPage } from '@/pages/CostCalculatorPage';
import { UsersPage } from '@/pages/UsersPage';
import { SettingsPage } from '@/pages/SettingsPage';

const queryClient = new QueryClient({
  defaultOptions: {
    queries: { retry: 1, refetchOnWindowFocus: false },
  },
});

function Protected({
  children,
  roles,
}: {
  children: React.ReactNode;
  roles?: string[];
}) {
  const { user, loading } = useAuth();
  if (loading) return <LoadingSpinner label="Verifying session..." />;
  if (!user) return <Navigate to="/login" replace />;
  if (roles && !roles.includes(user.role)) {
    return <Navigate to={user.role === 'doctor' ? '/doctor' : '/admin'} replace />;
  }
  return <AppShell>{children}</AppShell>;
}

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <AuthProvider>
        <ProjectProvider>
          <BrowserRouter>
            <Routes>
              <Route path="/" element={<LandingPage />} />
              <Route path="/login" element={<LoginPage />} />
              <Route path="/register" element={<RegisterPage />} />

              <Route path="/admin" element={<Protected roles={['admin', 'viewer']}><AdminDashboardPage /></Protected>} />
              <Route path="/doctor" element={<Protected roles={['doctor', 'admin']}><DoctorDashboardPage /></Protected>} />
              <Route path="/projects" element={<Protected><ProjectsPage /></Protected>} />
              <Route path="/datasets" element={<Protected roles={['admin', 'viewer']}><DatasetsPage /></Protected>} />
              <Route path="/gallery" element={<Protected><GalleryPage /></Protected>} />
              <Route path="/viewer" element={<Protected><ImageViewerPage /></Protected>} />
              <Route path="/viewer/:imageId" element={<Protected><ImageViewerPage /></Protected>} />
              <Route path="/annotate" element={<Protected roles={['doctor', 'admin']}><AnnotationWorkspacePage /></Protected>} />
              <Route path="/annotate/:imageId" element={<Protected roles={['doctor', 'admin']}><AnnotationWorkspacePage /></Protected>} />
              <Route path="/active-learning" element={<Protected roles={['admin']}><ActiveLearningConfigPage /></Protected>} />
              <Route path="/training" element={<Protected roles={['admin']}><ModelTrainingPage /></Protected>} />
              <Route path="/models" element={<Protected><ModelVersionsPage /></Protected>} />
              <Route path="/review-queue" element={<Protected><ReviewQueuePage /></Protected>} />
              <Route path="/history" element={<Protected><AnnotationHistoryPage /></Protected>} />
              <Route path="/analytics" element={<Protected><ResearchAnalyticsPage /></Protected>} />
              <Route path="/experiments" element={<Protected><ExperimentsPage /></Protected>} />
              <Route path="/cost-calculator" element={<Protected><CostCalculatorPage /></Protected>} />
              <Route path="/users" element={<Protected roles={['admin']}><UsersPage /></Protected>} />
              <Route path="/settings" element={<Protected><SettingsPage /></Protected>} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </BrowserRouter>
        </ProjectProvider>
      </AuthProvider>
    </QueryClientProvider>
  );
}

export default App;
