import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

export default defineConfig({
  server: {
    proxy: {
      '/api': {
        target: process.env.BRAINSCAN_API_TARGET || 'http://127.0.0.1:8000',
        rewrite: path => path.replace(/^\/api(?=\/|$)/, ''),
      },
    },
  },
  build: {
    rolldownOptions: {
      input: {
        landing: fileURLToPath(new URL('./index.html', import.meta.url)),
        analysis: fileURLToPath(new URL('./analysis/index.html', import.meta.url)),
        brain: fileURLToPath(new URL('./brain/index.html', import.meta.url)),
      },
    },
  },
});
