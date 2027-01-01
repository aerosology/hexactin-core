import { defineConfig } from '@playwright/test';

// Runs the production build: all tests with the isolation headers, and a few, tagged `@single`, without them, where the core has one thread.
const port = Number(process.env.TOPO_E2E_PORT ?? 4310);
const url = (p: number) => `http://localhost:${String(p)}`;
const server = (p: number, isolated: '0' | '1') => ({
  // Allows two preview servers in one project.
  command: `npx vite preview --mode e2e --port ${String(p)} --strictPort --bypass-lock`,
  url: `${url(p)}/worker.js`,
  env: { TOPO_ISOLATED: isolated },
  reuseExistingServer: false,
});

export default defineConfig({
  testDir: 'test/browser',
  // Each test computes on all threads.
  workers: 1,
  timeout: 30_000,
  reporter: [['list']],
  projects: [
    { name: 'chromium', metadata: { build: 'threaded' }, use: { browserName: 'chromium', baseURL: url(port) } },
    { name: 'firefox', metadata: { build: 'threaded' }, use: { browserName: 'firefox', baseURL: url(port) } },
    { name: 'chromium-single', grep: /@single/, metadata: { build: 'single' }, use: { browserName: 'chromium', baseURL: url(port + 1) } },
  ],
  webServer: [server(port, '1'), server(port + 1, '0')],
});
