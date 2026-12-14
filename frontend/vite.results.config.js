import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { resolve } from 'path'
import { existsSync, renameSync, rmSync } from 'fs'

function renameResultsHtmlToIndex() {
  return {
    name: 'rename-results-html-to-index',
    closeBundle() {
      const outDir = resolve(__dirname, 'dist-results')
      const src = resolve(outDir, 'results.html')
      const dst = resolve(outDir, 'index.html')
      if (existsSync(src)) {
        if (existsSync(dst)) rmSync(dst)
        renameSync(src, dst)
      }
    },
  }
}

export default defineConfig({
  plugins: [react(), renameResultsHtmlToIndex()],
  base: './',
  build: {
    outDir: 'dist-results',
    emptyOutDir: true,
    rollupOptions: {
      input: resolve(__dirname, 'results.html'),
    },
  },
})
