"""Third review, point 1: the ridge result as a proposition, with its consequences in 3.3 and 5.4."""
import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc

D = '/tmp/claude-1018/s/533246995823/scratchpad/draft/'
m = Doc(D + 'paper/main.tex')

a = m.s.index("Ridge regression shows what the difference depends on.")
b = m.s.index(r"\subsection{Fine-tuned networks}")
m.s = m.s[:a] + r'''Ridge regression shows what the difference depends on. Let $x_i(t)$ be the input available for date $i$ at origin $t$. We fit the coefficients with penalty $\lambda$ on inputs from one or more training origins. Date $i$ enters at origin $u$ with weight $w_i(u)$, where $\sum_uw_i(u)=1$, so $m_i=\sum_uw_i(u)\,x_i(u)$ is its mean training input. Let $G=\big(\sum_{i,u}w_i(u)\,x_i(u)\,x_i(u)^\top+\lambda I\big)^{-1}$, and let $\|v\|_G^2=v^\top Gv$ measure squared length as the fitted model weights it.

\begin{proposition}
\label{prop:terms}
Let the inputs be fixed and the outcomes have independent noise of variance $\sigma^2$. For a fresh draw of the outcome, the expected optimism of the squared error of date $i$ at origin $t$ is $\Omega_i(t)=2\sigma^2\,x_i(t)^\top G\,m_i$. For two origins $s$ and $t$,
\begin{equation}
\begin{aligned}
 \Omega_i(s)-\Omega_i(t)&=\sigma^2\big[\underbrace{\|x_i(t)-m_i\|_G^2-\|x_i(s)-m_i\|_G^2}_{\text{distance}}\\
 &\quad+\underbrace{\|x_i(s)\|_G^2-\|x_i(t)\|_G^2}_{\text{size}}\big].
\end{aligned}
 \label{eq:terms}
\end{equation}
\end{proposition}

The first part is the covariance penalty of \citet{efron2004}, and the second follows by expanding the squares (Appendix~\ref{app:proof}). If every date is trained at $s$, the distance term is $\|x_i(s)-x_i(t)\|_G^2$, which is zero only if the two inputs coincide. The backtest then favours the training origin, unless the other input is so much longer that the size term outweighs the distance. If every date is trained at both origins with equal weight, $m_i$ lies halfway between the two inputs, so the distances cancel exactly and only the size term is left. If the dates are divided between the origins, the distance term of each date still points toward its own training origin, and the two groups cancel only on average. Nothing in the proposition is specific to forecast origins, so it also covers other changes of the input, such as a shorter history.

A single new reading can set two inputs far apart. When inputs count back from the forecast origin, as in the models we study, each new reading moves all earlier ones by one position. In ridge regressions with $\lambda=1$ trained at 16:30 on two electricity datasets, about a third of the optimism is left after half an hour and less than a tenth at midnight (Figure~\ref{fig:transfer}). The proposition puts the bias between 16:30 and midnight at 94 and 95\% of the optimism at 16:30, and cross-fitting gives 96 and 93\%. The size term takes back about two fifths of the distance term, because inputs that the model was not fitted to are longer in its norm. With every date trained at both origins, the predicted bias is below 1\% and the cross-fitted one at most 3\% (Appendix~\ref{app:ridgedata}).

''' + m.s[b:]

m.sub(r'''The inner product takes the place of the cross-leverage. At the training origin it is a squared length, up to the scaling. At another origin the two gradients point in different directions, which usually makes it smaller, so less optimism is left. The approximation ignores''',
r'''The inner product has the form of $\Omega_i(t)$, with gradients in place of inputs, so a distance and a size term separate two origins here as well. The approximation ignores''')
m.sub(r'''The bias should point toward whichever origin was used in training, grow with each pass over a target however large the archive, and arise for any other change of input, such as a shorter history. If every target is trained at both origins, the inner product of their gradients enters both forecasts alike. Only the difference between their squared lengths remains, so the bias should shrink, though not always to zero. These predictions concern averages, because the cross-leverage of a single date can exceed its leverage.''',
r'''The bias should point toward whichever origin was used in training, grow with each pass over a target however large the archive, and arise for any other change of input. Training every target at both origins should shrink it, though not always to zero, because the size term remains. These predictions concern averages, because for a single date the size term can outweigh the distance.''')
m.sub(r'''Training every target at both origins removes most of the bias. The inner product in Equation~\eqref{eq:gradient} then enters both forecasts alike, and only the difference between the squared lengths of the two gradients is left. Alternating''',
r'''Training every target at both origins removes most of the bias, because the distance term cancels (Proposition~\ref{prop:terms}). Alternating''')
m.sub(r'''Dividing the dates between two origins is not enough. When half''', r'''Dividing the dates between two origins is not enough, because the distance term of each target remains. When half''')
m.sub(r'''the closed form from a single fit (Equation~\ref{eq:ridge})''', r'''the closed form from a single fit (Appendix~\ref{app:deletion})''')
m.sub(r'''For ridge regression, a known influence formula gives the optimism left at a second forecast origin in closed form, from the similarity of the two inputs, and it agrees with cross-fitted losses at 17 origins. A first-order argument suggests the same dependence for fine-tuned networks and gives the direction of the bias (Section~\ref{sec:method}).''',
r'''For ridge regression, the expected bias between two forecast origins is a difference in distance from the mean training input plus a difference in size, and training at both origins cancels the first exactly (Proposition~\ref{prop:terms}). It agrees with cross-fitted losses. A first-order argument carries the result over to fine-tuned networks (Section~\ref{sec:method}).''')
m.sub(r'''For ridge regression, the optimism of the in-sample error at another origin follows in closed form from the similarity of the two inputs, and a first-order argument suggests the same for neural networks.''',
r'''For ridge regression, the resulting bias is exactly the squared distance between the two inputs, as the model weights them, plus a difference in their size, and a first-order argument suggests the same for neural networks.''')
m.save()

r = Doc(D + 'app_ridge.tex')
r.sub(r'''\subsection{Removing dates from a ridge regression}
\label{app:deletion}

Let the rows of $X$''', r'''\subsection{Proof of Proposition~\ref{prop:terms}}
\label{app:proof}

The coefficients that minimise $\sum_{i,u}w_i(u)\,(y_i-x_i(u)^\top\beta)^2+\lambda\|\beta\|^2$ are $\hat\beta=G\sum_jm_jy_j$, because the weights of each date multiply the same outcome. The forecast of date $i$ from origin $t$ is therefore $\hat y_i(t)=x_i(t)^\top G\sum_jm_jy_j$, and with independent noise its covariance with $y_i$ is $\sigma^2x_i(t)^\top G\,m_i$. For squared error and any rule $\hat y_i$, the expected error on a fresh draw of the outcome exceeds the expected in-sample error by twice this covariance \citep{efron2004}, which gives $\Omega_i(t)$. For any vectors $a$, $b$ and $m$, expanding the squares gives
\begin{equation}
 2(a-b)^\top G\,m=\|b-m\|_G^2-\|a-m\|_G^2+\|a\|_G^2-\|b\|_G^2 .
 \label{eq:squares}
\end{equation}
Setting $a=x_i(s)$, $b=x_i(t)$ and $m=m_i$ and multiplying by $\sigma^2$ gives Equation~\eqref{eq:terms}. \qed

Suppose date $i$ is trained at $s$ with weight $w$ and at $t$ with weight $1-w$. The distance term is then $(2w-1)\,\|x_i(s)-x_i(t)\|_G^2$. It is proportional to the imbalance between the two origins, vanishes for $w=\tfrac12$ and points toward $t$ for $w<\tfrac12$. Since $G$ is positive definite for $\lambda>0$, it is otherwise zero only if the two inputs coincide. Summed over dates, the size term is the trace of $G\,(X_s^\top X_s-X_t^\top X_t)$, where the rows of $X_s$ and $X_t$ are the inputs at the two origins. It vanishes if the inputs at both origins have the same second moments. With several outputs, as in our regressions, $\sigma^2$ is the sum of their noise variances.

\subsection{Removing dates from a ridge regression}
\label{app:deletion}

A backtest compares in-sample errors with errors on dates that the fit has not seen. For a fit at one origin $s$, both follow from the same fit. Let the rows of $X$''')
r.sub(r'''For a single date this is Equation~\eqref{eq:ridge}, which is Proposition~2 of \citet{zhangzhang2022} with a linear kernel and a test point that carries the outcome of the removed training point.

The formula does not make the training origin the worst one for every date, because a cross-leverage can exceed the leverage or be negative. For fixed inputs, a noise variance of $\sigma^2$ and a fresh draw of the outcome, expected optimism at origin $t$ is $2\sigma^2h_i(t)$ \citep{efron2004}. The difference in expected optimism between two origins, which is what biases the backtest, is then $2\sigma^2[h_i(s)-h_i(t)]$ averaged over dates.''',
r'''For a single date with cross-leverage $h_i(t)=x_i(t)^\top G\,x_i(s)$ it reduces to
\begin{equation}
 e_i(t)^2-r_i(t)^2=2h_i(t)\,e_i(t)\,e_i(s)-h_i(t)^2e_i(s)^2 ,
 \label{eq:ridge}
\end{equation}
which is Proposition~2 of \citet{zhangzhang2022} with a linear kernel and a test point that carries the outcome of the removed training point. To first order in the leverages, its expectation is the $2\sigma^2h_i(t)$ of Proposition~\ref{prop:terms}. Neither result makes the training origin the worst one for every date, because a cross-leverage can exceed the leverage or be negative.''')
r.sub(r'''A larger penalty smooths over neighbouring inputs''', r'''A larger penalty smooths over neighbouring inputs''')
r.sub(r'''and with $\lambda=0.1$, 2\% and 4\%.
''', r'''and with $\lambda=0.1$, 2\% and 4\%.

Table~\ref{tab:terms} splits the bias between 16:30 and midnight into the two terms of Proposition~\ref{prop:terms}. Both follow from the inputs alone once they are divided by the optimism at 16:30, because $\sigma^2$ cancels. After training at one origin, the distance term was 1.3 to 2.1 times this optimism. The size term had the opposite sign and took back 32 to 54\% of it. Inputs from the other origin are longer in the norm of $G$, which gives most weight to directions in which the training inputs vary little. Their second moments also differ, because moving the origin shifts the window against the daily cycle. The sum of the two terms, 80 to 98\%, was close to the 75 to 100\% measured by cross-fitting.

Training every date at both origins removed the distance term and left a size term of $-0.1$ to 1.4\%. Cross-fitting gave $-5.4$ to 3.1\%. When one date of each pair was trained at each origin, both groups kept their distance term, with opposite signs, and a bias of 87 to 103\% toward their own origin (72 to 120\% measured). A regression trained at all 17 origins, the counterpart of random origins, had a predicted bias of 0.1 to 2.9\%.

\begin{table}[htbp]
\centering\footnotesize
\caption{\textbf{Training at both origins cancels the distance term, whereas dividing the dates leaves it in each group.} Difference in optimism between 16:30 and midnight for ridge regressions, split into the two terms of Proposition~\ref{prop:terms}, in per cent of the optimism at 16:30 of the regression trained only there. Positive values favour the 16:30 forecast. Sum is the predicted bias, and Measured is the bias found by cross-fitting (five folds, four repetitions). In the divided design one date of each pair is trained at 16:30 and the other at midnight.}
\label{tab:terms}
\setlength{\tabcolsep}{3.5pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}
\toprule
& \multicolumn{4}{c}{SENSE} & \multicolumn{4}{c}{Portugal}\\
\cmidrule(lr){2-5}\cmidrule(l){6-9}
Trained at & Distance & Size & Sum & Measured & Distance & Size & Sum & Measured\\
\midrule
%ROWS:terms
\bottomrule
\end{tabular*}
\end{table}
''')
r.sub(r'''Training at 16:30 then leaves the coefficients of the later readings at zero, and the forecast and its optimism are the same at every later origin.''',
r'''Training at 16:30 then leaves the coefficients of the later readings at zero, and the forecast and its optimism are the same at every later origin. The distance term of Proposition~\ref{prop:terms} is still positive, because the inputs differ, and the size term cancels it exactly.''')
r.save()
