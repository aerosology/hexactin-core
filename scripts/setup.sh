#!/usr/bin/env bash
# Prepares a fresh checkout or worktree. Running it again does only what is missing.
#   scripts/setup.sh [--browsers]     --browsers: also the browsers for `npm run e2e`
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"

if [ "$(node -p 'process.versions.node.split(".")[0] >= 22' 2>/dev/null)" != true ]; then
  echo "Node 22 or newer is needed (https://nodejs.org), found: $(node --version 2>/dev/null || echo none)" >&2
  exit 1
fi
if ! command -v rustup >/dev/null; then
  echo "rustup is needed: https://rustup.rs" >&2
  exit 1
fi
if ! command -v cmake >/dev/null; then
  echo "Without cmake (https://cmake.org) the command line and its tests cannot be built." >&2
fi

# The toolchain, its components and the wasm target are pinned in core/rust-toolchain.toml.
(cd core && (rustc --version >/dev/null 2>&1 && cargo clippy --version >/dev/null 2>&1 || rustup toolchain install))

need=$(grep -A1 '^name = "wasm-bindgen"$' core/Cargo.lock | sed -n 's/^version = "\(.*\)"$/\1/p')
if [ "$(wasm-bindgen --version 2>/dev/null | cut -d' ' -f2)" != "$need" ]; then
  cargo install wasm-bindgen-cli --version "$need" --locked
fi

[ -d node_modules ] && [ node_modules -nt package-lock.json ] || npm ci
npm run build:wasm
npm run build

if [ "${1:-}" = "--browsers" ]; then
  # On a bare machine the browsers also need system libraries, which only root can install.
  (cd module && npx playwright install $([ "$(id -u)" = 0 ] && echo --with-deps) chromium firefox)
fi
echo "Ready."
