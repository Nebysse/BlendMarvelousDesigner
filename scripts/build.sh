#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
b="${1:-blender}"
if [[ "$b" == */* ]]; then b="$(realpath "$b")"; fi
test_mode="${2:-}"
if [[ -n "$test_mode" && "$test_mode" != "--test" ]]; then
  echo "Usage: $0 [/path/to/blender] [--test]" >&2; exit 2
fi
cd "$root"
version="$(sed -n 's/^version = "\([^"]*\)"/\1/p' zhilan/blender_manifest.toml)"
mkdir -p dist build
package="$root/dist/zhilan-$version-linux-x64.zip"
profile="$(mktemp -d "$root/build/check-linux-XXXXXXXX")"
# The isolated profile is intentionally retained under ignored build/ for logs.
export BLENDER_USER_RESOURCES="$profile"
mkdir -p "$profile/extensions/user_default"
"$b" --background --factory-startup --offline-mode --command extension validate "$root/zhilan"
"$b" --background --factory-startup --offline-mode --command extension build --source-dir "$root/zhilan" --output-filepath "$package"
"$b" --background --factory-startup --offline-mode --command extension validate "$package"
if [[ "$test_mode" == "--test" ]]; then
  py="$("$b" --background --factory-startup --offline-mode --python-expr 'import sys; print("ZHILAN_PYTHON="+sys.executable)' | sed -n 's/^ZHILAN_PYTHON=//p' | tail -1)"
  [[ -x "$py" ]] || { echo "Bundled Python not found" >&2; exit 1; }
  "$py" -B -m unittest discover -s tests
  "$b" --background --factory-startup --offline-mode --command extension install-file -r user_default -e "$package"
  "$b" --background --offline-mode --python-exit-code 1 --python tests/smoke.py
  "$b" --background --offline-mode --python-exit-code 1 --python tests/fit_state.py
  "$b" --background --offline-mode --python-exit-code 1 --python tests/fit_panels.py
  "$b" --background --offline-mode --python-exit-code 1 --python tests/wardrobe_sync.py
  "$b" --background --factory-startup --offline-mode --python-exit-code 1 --python tests/selected_sim.py
  "$b" --background --offline-mode --python-exit-code 1 --python tests/fit_transfer.py
  "$b" --background --factory-startup --offline-mode --python-exit-code 1 --python tests/simulate_cpu.py
fi
sha256sum "$package"
