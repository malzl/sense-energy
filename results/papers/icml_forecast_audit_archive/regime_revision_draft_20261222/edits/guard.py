"""Install guard: refuse to overwrite files of the paper folder that changed since the last install."""
import os
p = "/tmp/claude-1018/s/533246995823/scratchpad/final_build.sh"
s = open(p).read()
old = '''[ -f $A/before_regime_revision_20261222/main.tex ] || { echo "no backup of the installed version"; exit 1; }
'''
new = old + '''OWN="main.tex supplements.tex references.bib Makefile main.pdf STATUS.md CLAIMS.md forecast_updates.html"
if [ -f $S/installed.sha256 ]; then
  (cd $P && sha256sum --quiet -c $S/installed.sha256) || { echo "not installed: the files above changed since the last install"; exit 1; }
else
  for f in $OWN; do cmp $P/$f $A/before_regime_revision_20261222/$f || { echo "not installed: $f differs from the backup"; exit 1; }; done
fi
'''
assert s.count(old) == 1
s = s.replace(old, new)
old = "echo installed\n"
assert s.count(old) == 1
s = s.replace(old, '''(cd $P && sha256sum $OWN figures/*.pdf replication/README.md replication/*/README.md > $S/installed.sha256)
echo installed
''')
open(p + ".new", "w").write(s); os.chmod(p + ".new", 0o775); os.replace(p + ".new", p)
