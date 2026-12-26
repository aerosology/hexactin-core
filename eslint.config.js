import js from '@eslint/js';
import globals from 'globals';
import tseslint from 'typescript-eslint';

export default tseslint.config(
  { ignores: ['module/dist', 'module/dist-e2e', 'module/dist-bench', 'module/playwright-report', 'module/test-results', 'module/src/wasm', 'core', 'node_modules'] },
  js.configs.recommended,
  ...tseslint.configs.strictTypeChecked,
  ...tseslint.configs.stylisticTypeChecked,
  {
    languageOptions: {
      globals: { ...globals.browser, ...globals.node },
      parserOptions: { project: 'module/tsconfig.json', tsconfigRootDir: import.meta.dirname },
    },
    rules: { quotes: ['error', 'single', { avoidEscape: true }] },
  },
  { files: ['**/*.js'], ...tseslint.configs.disableTypeChecked },
);
