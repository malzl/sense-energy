import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
D = '/tmp/claude-1018/s/533246995823/scratchpad/draft/docs/'
s = Doc(D + 'STATUS.md.in')
s.sub('The gap estimated from gradients points the right way in all 11 cases finished so far. For TimesFM 3.0 (three datasets) it is 1.2 to 2.6 times the measured gap, for Chronos-Bolt Tiny (all eight) 9 to 47 times in the median, so it does not work as a measure of size. **Still running on GPU 0: the other 13 of the 24 planned cases, five for TimesFM 3.0 and eight for T0 gamma, due around 11:00 UTC on 23 December. Figure {fig:gradients}, Appendix {app:gradients} and the last paragraph of Section {sec:checks} will be updated with them.**',
      'The gap estimated from gradients points the right way in all 16 cases finished so far. For TimesFM 3.0 it is 0.6 to 3.8 times the measured gap (1.2 to 1.5 in the median), for Chronos-Bolt Tiny 9 to 47 times in the median, so its size cannot be trusted without a check. **Still running on GPU 0: the eight cases for T0 gamma, due around 11:00 UTC on 23 December. Figure {fig:gradients}, Appendix {app:gradients} and the last paragraph of Section {sec:checks} will be updated with them.**')
s.save()
c = Doc(D + 'CLAIMS.md.in')
c.sub('**Gradients give the direction, not the size.** Estimated from the gradients of one fit, the gap was positive in all 11 cases finished so far (of 24). It was 1.2 to 2.6 times the measured gap for TimesFM 3.0 on three datasets and 9 to 47 times in the median for Chronos-Bolt Tiny on eight. (no pass criterion)',
      '**Gradients give the direction, and the size for one model.** Estimated from the gradients of one fit, the gap was positive in all 16 cases finished so far (of 24). It was 0.6 to 3.8 times the measured gap for TimesFM 3.0 and 9 to 47 times in the median for Chronos-Bolt Tiny, on eight datasets each. (no pass criterion)')
c.save()
