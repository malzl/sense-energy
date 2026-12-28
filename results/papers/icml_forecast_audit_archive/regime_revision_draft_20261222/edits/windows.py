"""Say precisely from where sampled windows predict a target day."""
import sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
D = "/tmp/claude-1018/s/533246995823/scratchpad/draft/"
e = Doc(D + "edit_supp.py")
e.sub("The latest origin that leaves 63 readings is 16:30, so no sampled window starts at midnight. The windows are spread over the whole record, however, and each target is trained rarely.",
      "The latest origin that leaves 63 readings is 16:30 on the day before the target, so no sampled window predicts a target day from a later origin. The windows are spread over the whole record, however, and each target is trained rarely.")
e.save()
m = Doc(D + "paper/main.tex")
m.sub(r"Sampled windows take their origin from anywhere in the record, as the AutoGluon and Chronos-2 libraries do \citep{agcode,c2fit}, which here means up to 16:30.",
      r"Sampled windows take their origin from anywhere in the record, as the AutoGluon and Chronos-2 libraries do \citep{agcode,c2fit}, here up to 16:30 on the day before a target.")
m.sub(r"None of them starts after 16:30, but they are spread over the whole record, so each target is trained rarely and has little optimism at either origin.",
      r"None of them predicts a target from later than 16:30, but they are spread over the whole record, so each target is trained rarely and has little optimism at either origin.")
m.save()
