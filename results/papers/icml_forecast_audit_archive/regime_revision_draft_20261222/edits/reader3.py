"""Corrections after the outside read, part 3: discussion, limitations, conclusion."""
import sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
m = Doc("/tmp/claude-1018/s/533246995823/scratchpad/draft/paper/main.tex")
m.para(r"\paragraph{Cover every compared input in training.}",
  r"""\paragraph{Train without favouring one input.}
If in-sample errors have to be compared, each target should have been trained equally often with every input in the comparison. A single origin in between is not enough. After 16 passes at ten times the usual learning rate, targets trained only at 17:00 still favoured the 16:30 forecast over the one at midnight by more than 20 points. For targets trained at 20:00, about midway, the interval included zero with the usual input layout (Appendix~\ref{app:neither}).""")
m.sub("Most software avoids the bias by default.", "Most software avoids the bias between forecast origins by default.")
m.sub("The size of the bias depends on the model, the learning rate and the number of passes, so our medians describe our settings.",
      "The size of the bias depends on the model, the data and the training settings, so our medians describe our settings.")
m.sub("Apart from the study of passes and the confirmation, we chose the comparisons after earlier analyses of some of the data.",
      "Apart from the study of passes and the confirmation, we chose the comparisons after earlier analyses of some of the data. We had scored pretrained models on both datasets of the confirmation before.")
m.sub("The bias grows with every pass over a target and extends to comparisons of context length.", "The bias grows with every pass over a target and extends to a comparison of context lengths.")
m.save()
