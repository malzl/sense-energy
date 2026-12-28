import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
D = '/tmp/claude-1018/s/533246995823/scratchpad/draft/'
m = Doc(D + 'paper/main.tex')
m.sub(r'''\begin{equation}
\begin{aligned}
 \Omega_i(s)-\Omega_i(t)=\sigma^2\big[&\|x_i(t)-m_i\|_G^2-\|x_i(s)-m_i\|_G^2\\
 &+\|x_i(s)\|_G^2-\|x_i(t)\|_G^2\big].
\end{aligned}
 \label{eq:terms}
\end{equation}''', r'''\begin{multline}
 \Omega_i(s)-\Omega_i(t)=\sigma^2\big[\|x_i(t)-m_i\|_G^2-\|x_i(s)-m_i\|_G^2\\
 +\|x_i(s)\|_G^2-\|x_i(t)\|_G^2\big].
 \label{eq:terms}
\end{multline}''')
m.sub(r'''We call the first line of Equation~\eqref{eq:terms} the distance term and the second the size term. If every date is trained at $s$, the distance term is $\|x_i(s)-x_i(t)\|_G^2$, which is zero only if the two inputs coincide. The backtest then favours the training origin, unless the other input is so much longer that the size term outweighs the distance. If every date is trained at both origins with equal weight, $m_i$ lies halfway between the two inputs, so the distances cancel exactly and only the size term is left. If the dates are divided between the origins, the distance term of each date still points toward its own training origin, and the two groups cancel only on average. Nothing in the proposition is specific to forecast origins, so it also covers other changes of the input, such as a shorter history.''',
r'''We call the first line of Equation~\eqref{eq:terms} the distance term and the second the size term. If every date is trained at $s$, the distance term is $\|x_i(s)-x_i(t)\|_G^2$, which is zero only if the two inputs coincide. The backtest then favours the training origin, unless the other input is so much longer that the size term outweighs the distance. If every date is trained at both origins with equal weight, $m_i$ lies halfway between the inputs, the distances cancel exactly and only the size term is left. If the dates are divided between the origins, the distance term of each date still points toward its own training origin, and the two groups cancel only on average. Nothing here is specific to forecast origins, so the proposition also covers a change in the length of the history.''')
m.save()
