import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

const root = path.dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  build: {
    rollupOptions: {
      input: {
        coevolution: path.resolve(root, 'coevolution.html'),
        capture: path.resolve(root, 'coevolution-capture.html'),
        demo: path.resolve(root, 'coevolution-demo.html'),
        v3demo: path.resolve(root, 'coevolution-v3-demo.html'),
        village: path.resolve(root, 'coevolution-village-demo.html'),
        windmill: path.resolve(root, 'coevolution-windmill-demo.html'),
        villageAerial: path.resolve(root, 'village-aerial.html'),
      },
    },
  },
});
