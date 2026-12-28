import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
c = Doc('/tmp/claude-1018/s/533246995823/scratchpad/draft/docs/CLAIMS.md.in')
claim = open('/tmp/claude-1018/s/533246995823/scratchpad/rev/example_claim.txt').read()
c.sub('| None of 30 studies and 16 tutorials (coded once', claim + '| None of 30 studies and 16 tutorials (coded once')
c.save()
