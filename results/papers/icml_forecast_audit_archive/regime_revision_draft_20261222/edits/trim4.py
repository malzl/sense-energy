"""Fourth round: caption of Figure 5, heading of 5.4, legend room in Figure 3b."""
import sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
m = Doc("/tmp/claude-1018/s/533246995823/scratchpad/draft/paper/main.tex")
m.sub(r"Points show the eight datasets. LoRA is low-rank adaptation.", r"Points show the eight datasets.")
m.sub(r"but below half a point with low-rank adapters, the default for this model in AutoGluon \citep{agcode} (Table~\ref{tab:rates}).",
      r"but below half a point with low-rank adapters (LoRA), the default for this model in AutoGluon (Table~\ref{tab:rates}).")
m.sub(r"\subsection{Training must not favour one of the compared origins}", r"\subsection{Training must treat the compared origins alike}")
m.sub(r"\item \textbf{A target has to be held out, or trained without favouring one of the compared origins.}", r"\item \textbf{A target has to be held out, or trained alike at every compared origin.}")
m.sub(r"\paragraph{Train without favouring one input.}", r"\paragraph{Or train alike on every compared input.}")
m.save()
p = Doc("/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice/figures.py")
p.sub("b.set_ylim(0.2, 170)", "b.set_ylim(0.12, 600)")
p.save()
