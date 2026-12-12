import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  build: { license: { fileName: 'THIRD-PARTY-NOTICES.txt' } },
  server: { proxy: { '/api': 'http://127.0.0.1:8000' } }
})
