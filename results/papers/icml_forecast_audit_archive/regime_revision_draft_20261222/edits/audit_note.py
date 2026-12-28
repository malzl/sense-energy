import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
a = Doc('/tmp/claude-1018/s/533246995823/scratchpad/draft/app_audit.tex')
a.sub('A single possible origin means daily or weekly data forecast one step ahead.}\n\\label{tab:audit}',
      'Two of the four studies with one fixed origin state the spacing of their windows without saying whether it holds for training. A single possible origin means daily or weekly data forecast one step ahead.}\n\\label{tab:audit}')
a.sub('at their latest releases on 22 December 2026, without running them (Table~\\ref{tab:libraries}).',
      'at their latest releases on 22 December 2026 (Table~\\ref{tab:libraries}).')
a.save()
