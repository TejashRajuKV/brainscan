import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

export default defineConfig({
  build: {
    rolldownOptions: {
      input: {
        landing: fileURLToPath(new URL('./index.html', import.meta.url)),
        analysis: fileURLToPath(new URL('./analysis/index.html', import.meta.url)),
      },
    },
  },
});
