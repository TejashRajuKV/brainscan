import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

const backend = process.env.BRAINSCAN_API_URL || 'http://127.0.0.1:8000';

export default defineConfig({
  server: {
    proxy: {
      '/api': backend,
      '/medcam': backend,
    },
  },
  build: {
    rolldownOptions: {
      input: {
        landing: fileURLToPath(new URL('./index.html', import.meta.url)),
        analysis: fileURLToPath(new URL('./analysis/index.html', import.meta.url)),
      },
    },
  },
});
