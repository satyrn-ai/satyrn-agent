#!/usr/bin/env bash
# Print the inference chain this machine actually uses, as one table.
# Read-only. No model names are hardcoded: every value is read from a live source.
set -u

echo "== 1. Where your agent's model route points =="
for f in "$HOME"/.dsh/profiles/*/cordis.patch.yml; do
  [ -r "$f" ] || continue
  echo "-- $f"
  grep -nE '^\s*(provider|model|baseURL):' "$f" | sed 's/^/   /'
done

echo
echo "== 2. What that endpoint says it serves =="
for f in "$HOME"/.dsh/profiles/*/cordis.patch.yml; do
  [ -r "$f" ] || continue
  base=$(grep -m1 'baseURL:' "$f" | sed 's/.*baseURL:[[:space:]]*//')
  [ -n "${base:-}" ] || continue
  url="${base%/}/models"
  echo "-- $url"
  curl -sS -m 8 "$url" 2>/dev/null | python3 -c '
import json,sys
try: d=json.load(sys.stdin)
except Exception as e: print("   (no JSON:",e,")"); raise SystemExit
for m in d.get("data",[]):
    print("   id       =",m.get("id"))
    print("   owned_by =",m.get("owned_by"))
    print("   ctx      =",m.get("max_model_len") or m.get("context_length"))
    for k,v in (m.get("meta",{}).get("routes") or {}).items(): print(f"   route {k:<16} = {v}")
' 2>/dev/null || echo "   (endpoint not reachable from here)"
done

echo
echo "== 3. Local inference endpoints on this machine =="
if command -v ss >/dev/null 2>&1; then ports=$(ss -ltn 2>/dev/null | awk '{print $4}' | grep -oE '[0-9]+$' | sort -un); else ports=""; fi
for p in 8080 8000 11434 11435 11436 11437 11438 11440 11455 11462 11484 11485 11490 11491; do
  body=$(curl -sS -m 4 "http://127.0.0.1:$p/v1/models" 2>/dev/null)
  case "$body" in *'"data"'*) echo "-- :$p"; echo "$body" | sed 's/^/   /' ;; esac
done

echo
echo "== 4. Which process owns each port (the step that names the weights) =="
for p in 8080 11435 11436 11437 11438 11440 11484 11485 11490 11491; do
  pid=$(ss -ltnp "sport = :$p" 2>/dev/null | grep -oE 'pid=[0-9]+' | head -1 | cut -d= -f2)
  [ -n "${pid:-}" ] || continue
  cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | cut -c1-260)
  model=$(printf '%s' "$cmd" | grep -oE '[^ ]*\.(gguf|safetensors)' | head -3)
  name=$(docker inspect "$(docker ps --format '{{.Id}} {{.Names}}' 2>/dev/null | grep -m1 "^$(docker inspect --format '{{.Id}}' "$pid" 2>/dev/null)"" 2>/dev/null || true)" 2>/dev/null)
  echo "-- :$p pid=$pid"
  echo "   cmd: $cmd"
  [ -n "${model:-}" ] && echo "   model file: $model"
done

echo
echo "== 5. Model files on disk (name and architecture only) =="
find /mnt /models /srv "$HOME" -maxdepth 6 \( -name '*.gguf' -o -name '*.safetensors' \) 2>/dev/null | sort -u | head -25

echo
echo "== Done. Write down: route, container or process, model file, window, licence source =="
echo "   Do not copy a name from a comment in code. Read it from the live endpoint or the file."
