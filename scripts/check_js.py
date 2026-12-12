import re
import sys
from pathlib import Path

import esprima

static = Path(sys.argv[1])
targets = []
html = (static / "index.html").read_text(encoding="utf-8")
m = re.search(r"\n<script>\n(.*?)\n</script>\n", html, re.S)
if m:
    targets.append(("index.html<inline>", m.group(1)))
for p in sorted(static.glob("*.js")):
    targets.append((p.name, p.read_text(encoding="utf-8")))
for p in sorted((static / "js").glob("*.js")) if (static / "js").exists() else []:
    targets.append((p.name, p.read_text(encoding="utf-8")))
ok = True
for name, code in targets:
    # esprima (ES2017) lacks ES2020 `??` / `?.` and ES2018 `\p{...}` — downlevel textually for syntax-only check
    code = code.replace("??", "||").replace("?.(", "(").replace("?.[", "[").replace("?.", ".")
    code = re.sub(r"catch\s*\{", "catch (_e) {", code)
    code = re.sub(r"\\p\{[^}]+\}", "A-Za-z0-9", code)
    try:
        esprima.parseScript(code, {"tolerant": False})
        print(f"OK   {name} ({len(code.splitlines())} lines)")
    except Exception as exc:  # esprima.Error
        ok = False
        print(f"FAIL {name}: {exc}")
sys.exit(0 if ok else 1)
