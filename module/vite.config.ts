import { defineConfig } from 'vite';
import { delivery } from './config/delivery.ts';
import { occtWithoutEval } from './config/occt-without-eval.ts';

/** Browsers share memory, and with it WebAssembly threads, only with these. TOPO_ISOLATED=0 tries the build with one thread. */
const headers: Record<string, string> =
  process.env.TOPO_ISOLATED === '0' ? {} : { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' };

export default defineConfig(({ mode }) => {
  const { module, worker } = delivery();
  const testing = mode === 'e2e';
  const measuring = mode === 'bench';
  return {
    base: './', // the module works in whatever folder it is served from
    plugins: testing || measuring ? [] : [module],
    preview: { headers: { ...headers, 'Content-Security-Policy': "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'" } },
    build: {
      target: 'es2024',
      outDir: testing ? 'dist-e2e' : measuring ? 'dist-bench' : 'dist',
      modulePreload: false,
      rolldownOptions: {
        // So that no file imports worker.js, see `delivery`.
        preserveEntrySignatures: 'strict',
        input: { worker: 'src/worker.ts', ...(testing && { page: 'test/browser/index.html' }), ...(measuring && { page: 'bench/index.html' }) },
        // The one name that a page has to know.
        output: { entryFileNames: ({ name }) => (name === 'worker' ? 'worker.js' : 'assets/[name]-[hash].js') },
      },
    },
    worker: { format: 'es', plugins: () => [occtWithoutEval(), worker] },
  };
});
