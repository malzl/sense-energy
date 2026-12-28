"""Room for the proposition: flatter equation, details that the appendix already gives."""
import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
D = '/tmp/claude-1018/s/533246995823/scratchpad/draft/'
m = Doc(D + 'paper/main.tex')
m.sub('\\newtheorem{theorem}{Theorem}[section]\n\\newtheorem{proposition}[theorem]{Proposition}', '\\newtheorem{proposition}{Proposition}')
m.sub(r'''\begin{aligned}
 \Omega_i(s)-\Omega_i(t)&=\sigma^2\big[\underbrace{\|x_i(t)-m_i\|_G^2-\|x_i(s)-m_i\|_G^2}_{\text{distance}}\\
 &\quad+\underbrace{\|x_i(s)\|_G^2-\|x_i(t)\|_G^2}_{\text{size}}\big].
\end{aligned}''', r'''\begin{aligned}
 \Omega_i(s)-\Omega_i(t)=\sigma^2\big[&\|x_i(t)-m_i\|_G^2-\|x_i(s)-m_i\|_G^2\\
 &+\|x_i(s)\|_G^2-\|x_i(t)\|_G^2\big].
\end{aligned}''')
m.sub(r'''The first part is the covariance penalty of \citet{efron2004}, and the second follows by expanding the squares (Appendix~\ref{app:proof}). If every date is trained at $s$, the distance term is''',
r'''The first part is the covariance penalty of \citet{efron2004}, and the second follows by expanding the squares (Appendix~\ref{app:proof}). We call the first line of Equation~\eqref{eq:terms} the distance term and the second the size term. If every date is trained at $s$, the distance term is''')
m.sub(r'''The size term takes back about two fifths of the distance term, because inputs that the model was not fitted to are longer in its norm. With every date trained at both origins, the predicted bias is below 1\% and the cross-fitted one at most 3\% (Appendix~\ref{app:ridgedata}).''',
r'''Here the size term takes back about two fifths of the distance term. With every date trained at both origins, the predicted bias is below 1\% and the cross-fitted one at most 3\% (Appendix~\ref{app:ridgedata}).''')
m.sub(r'''The bias does not hinge on the use of percentages. In absolute CRPS, the in-sample benefit fell short just as consistently (Appendices~\ref{app:gap} and~\ref{app:domaingaps}).''',
r'''In absolute CRPS, the in-sample benefit fell short just as consistently (Appendices~\ref{app:gap} and~\ref{app:domaingaps}).''')
m.sub(r''' because the size term remains. These predictions concern averages, because for a single date the size term can outweigh the distance.''', r''' because the size term remains.''')
m.sub(r'''How strongly each pass acts depends on the training settings and the model. Smaller batches take more steps per pass. On hourly temperature, the gap of Chronos-Bolt Tiny was 16.4 points after about 20 passes in batches of 32 and 3.0 after up to 16 in batches of 128 (Appendix~\ref{app:weather}). Chronos-2''',
r'''How strongly each pass acts depends on the training settings and the model. Chronos-2''')
m.save()
r = Doc(D + 'app_ridge.tex')
r.sub(r'''Neither result makes the training origin the worst one for every date, because a cross-leverage can exceed the leverage or be negative.''',
r'''Neither result makes the training origin the most optimistic one for every single date, because the size term of a date can outweigh its distance term. The backtest averages over dates.''')
r.save()
