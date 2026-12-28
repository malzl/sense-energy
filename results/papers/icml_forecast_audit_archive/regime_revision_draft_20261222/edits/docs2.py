import sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
D = "/tmp/claude-1018/s/533246995823/scratchpad/draft/docs/"
s = Doc(D + "STATUS.md.in")
s.sub("and 22.4 and 23.9 with a validated number of trees.", "and 22.4 and 23.9 with a larger model (255 leaves, number of trees chosen by validation).")
s.sub("Fixed positions keep more than 90% in models trained from scratch and 60 to 76% in Chronos-Bolt Tiny.",
      "Fixed positions keep more than 90% in models trained from scratch and 60 to 76% in Chronos-Bolt Tiny, although in SENSE hiding the new readings alone gives the same 59 to 60%.")
s.sub("**References.** The review asked", """**A second outside read.** Another AI agent read the finished draft with its appendices and listed 35 points. The factual ones were checked against the data and the code before anything was changed. The main text was then shortened again to eight pages. What the paper now says differently:
- Sampled windows do not "visit every origin" in the main experiment. None of them predicts a target from later than 16:30. Their small gap comes from little optimism at both origins, at most 14% of that after training at 16:30.
- Alternating the origin leaves two clear exceptions, COVID-19 cases with TimesFM 3.0 and T0 gamma (5.9 and 7.2 points, a third and a half of the bias).
- The gap follows the passes only at a fixed batch size and learning rate. On hourly temperature it was 16.4 points in batches of 32 and 3.0 in batches of 128 after a similar number of passes.
- The boosted trees with gaps of 22 to 24 points are a larger model as well as a validated one. The text had only mentioned validation.
- The planned test names its hypotheses, says that the seven zones without copies were an unplanned split, and reports that validation at 16:00 would have stopped earlier, with gaps of 26 and 15 points in place of 47 and 146. For traffic the update was worse on held-out days too.
- Percentages widen a gap when the in-sample loss becomes small. Relative to the held-out loss, the median over the 24 cases is 9.3 points instead of 9.0, but 47 and 146 become 26 and 60, and 22 and 24 become 15 and 16 (Appendix {app:gap}).
- The gradients at the pretrained weights reproduce the decline of optimism in four of eight cases and fall too fast in the other four.
- Models trained at random origins also show a dip, at the first origin of their range, which had not been predicted.

**References.** The review asked""")
s.sub("All 43 entries were checked on 23 December:", "All 45 entries were checked on 23 December:")
s.save()
c = Doc(D + "CLAIMS.md.in")
import re
for k, line in enumerate(c.s.split("\n")):
    if re.search(r"validated|visit every|at most 8|about half|3 to 13|error of 1\.8|even larger|sampled windows", line): print(k + 1, line[:420])
