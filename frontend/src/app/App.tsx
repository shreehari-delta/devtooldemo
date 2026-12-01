import React, { useState } from 'react';
import { BrowserRouter, Route, Routes } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { AppShell } from '../components/layout/AppShell';
import { OverviewPage } from '../pages/OverviewPage';
import { WorkbenchPage } from '../pages/WorkbenchPage';
import { ExperimentsLabPage } from '../pages/ExperimentsLabPage';
import { ModelLabPage } from '../pages/ModelLabPage';
import { AdaptiveEngineerPage } from '../pages/AdaptiveEngineerPage';
import { AuditHistoryPage } from '../pages/AuditHistoryPage';
import { MobileApprovalPage } from '../pages/MobileApprovalPage';
import { SystemHealthPage } from '../pages/SystemHealthPage';
import { BuildStudioPage } from '../pages/BuildStudioPage';

export function App() {
  const [queryClient] = useState(
    () =>
      new QueryClient({
        defaultOptions: {
          queries: {
            staleTime: 10_000,
            refetchOnWindowFocus: false,
          },
        },
      })
  );

  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <AppShell>
          <Routes>
            <Route path="/" element={<OverviewPage />} />
            <Route path="/workbench" element={<WorkbenchPage />} />
            <Route path="/engineer" element={<AdaptiveEngineerPage />} />
            <Route path="/build-studio" element={<BuildStudioPage />} />
            <Route path="/experiments" element={<ExperimentsLabPage />} />
            <Route path="/models" element={<ModelLabPage />} />
            <Route path="/history" element={<AuditHistoryPage />} />
            <Route path="/health" element={<SystemHealthPage />} />
            <Route path="/approve/:approvalId" element={<MobileApprovalPage />} />
          </Routes>
        </AppShell>
      </BrowserRouter>
    </QueryClientProvider>
  );
}

export default App;
