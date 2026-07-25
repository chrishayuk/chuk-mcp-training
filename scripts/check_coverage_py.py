#!/usr/bin/env python3
"""Per-file coverage gate for the Python packages: every file >= 90% lines.

The Python half of `check_coverage.py`'s rule, applied to `mcp/` (the MCP tool
surface) and `introspect/` (the on-GPU capture library). Same threshold, same
no-allowlist policy; only the input format differs — coverage.py's JSON report
rather than cargo-llvm-cov's.

One deliberate asymmetry with the Rust gate: coverage.py is pointed at the
package under `source =` (see each pyproject), so **test files are not
measured**. On the Rust side llvm-cov counts test code as covered lines, which
flatters a file that carries a big test module. Measuring source only is the
stricter reading, and it is the one that matches what these numbers are for.

Usage:
  cd mcp && uv run coverage run -m pytest && uv run coverage json -o - \\
    | python3 ../scripts/check_coverage_py.py mcp
"""

import json
import sys

THRESHOLD = 90.0

label = sys.argv[1] if len(sys.argv) > 1 else "python"
data = json.load(sys.stdin)

rows = []
for name, entry in sorted(data["files"].items()):
    summary = entry["summary"]
    if summary["num_statements"] == 0:
        continue  # nothing executable (e.g. a bare re-export)
    rows.append((name, summary["percent_covered"], summary["num_statements"]))

rows.sort(key=lambda r: r[1])
failures = [r for r in rows if r[1] < THRESHOLD]

width = max((len(r[0]) for r in rows), default=10)
for name, pct, statements in rows:
    tag = "FAIL" if pct < THRESHOLD else "  ok"
    print(f"{tag}  {name:<{width}}  {pct:6.2f}%  ({statements} statements)")

if not rows:
    print(f"\nno Python files measured for {label} — is coverage pointed at the package?",
          file=sys.stderr)
    sys.exit(1)

if failures:
    print(f"\n{len(failures)} {label} file(s) below {THRESHOLD}% line coverage", file=sys.stderr)
    for name, pct, statements in failures:
        print(f"  {name}  {pct:.2f}%  ({statements} statements)", file=sys.stderr)
    sys.exit(1)

print(f"\nall {len(rows)} {label} files >= {THRESHOLD}% line coverage")
