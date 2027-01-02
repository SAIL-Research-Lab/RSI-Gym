# Read top-level scalars from configs/<name>.yaml (or its gitignored .bk with the real
# values) without python (envs may not exist yet).
#   cfg_get envs mamba_root
# Requires ROOT. Nested keys, lists and multi-line values are not supported.
cfg_get() {
  local file="$ROOT/configs/$1.yaml" key="$2" val
  [ -f "$file.bk" ] && file="$file.bk"   # real values (gitignored) over placeholders
  val="$(awk -v k="$key" '
    $0 ~ "^"k":" { sub("^"k":[ \t]*", ""); sub(/[ \t]+#.*$/, ""); gsub(/^["'\'']|["'\'']$/, ""); print; exit }
  ' "$file")"
  [ -n "$val" ] || { echo "missing '$key' in $file" >&2; return 1; }
  printf '%s\n' "$val"
}
