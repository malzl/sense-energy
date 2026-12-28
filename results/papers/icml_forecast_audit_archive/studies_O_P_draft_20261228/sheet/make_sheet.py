"""Check sheet for a second coder: every claim of the audit with its link and the source lines behind it.

Reads the stored copies of the libraries as text. Nothing from them is imported or run.
"""
import ast, csv, re, sys
from pathlib import Path

S = Path('/tmp/claude-1018/s/533246995823/scratchpad')
SRC = S / 'libaudit'
OUT = Path(sys.argv[1])
GH = 'https://github.com/'
AG = 'timeseries/src/autogluon/timeseries/'
W, P, B = 'Default training windows', 'Spacing argument', 'Scores training dates'

LIBS = [
 ('AutoGluon-TimeSeries 1.6.4', 'gh_autogluon', 'autogluon/autogluon/blob/v1.6.4/',
  ('Random origins', 'Fine-tuning of Chronos and Chronos-Bolt draws training windows at random positions. (Chronos-2 is passed on to the library in the next block.)',
   [(AG + 'models/chronos/utils.py', 86, 87), (AG + 'models/chronos/utils.py', 110, 114)]),
  ('None', 'No hyperparameter of Chronos-2 or of Chronos and Chronos-Bolt sets where training windows start.',
   [(AG + 'models/chronos/chronos2.py', 191, 211), (AG + 'models/chronos/model.py', 380, 399)]),
  ('Yes', 'evaluate(), leaderboard() and backtest_predictions() score the data passed by the user with the fitted models, without refitting them.',
   [(AG + 'predictor.py', 1285, 1288), (AG + 'trainer/trainer.py', 1013, 1023)])),
 ('Chronos 3.0.0 (chronos-forecasting)', 'gh_chronos', 'amazon-science/chronos-forecasting/blob/v3.0.0/',
  ('Random origins', 'Each training sample cuts a series at a random time step.', [('src/chronos/chronos2/dataset.py', 146, 148)]),
  ('None', 'fit() has no argument for the spacing or the position of training windows.', [('src/chronos/chronos2/pipeline.py', 103, 123)]),
  ('Yes, benchmark helper', 'predict_fev() forecasts every window of a benchmark task with the model it is called on. It fits only if asked to, and then on the first window only.',
   [('src/chronos/chronos2/pipeline.py', 1019, 1022), ('src/chronos/chronos2/pipeline.py', 1037, 1045)])),
 ('Darts 0.48.1', 'gh_darts', 'unit8co/darts/blob/0.48.1/',
  ('Every origin', 'By default all sub-slices of the series are used for training (stride 1).',
   [('docs/userguide/torch_forecasting_models.md', 175, 175), ('darts/models/forecasting/torch_forecasting_model.py', 961, 961)]),
  ('stride', 'fit() takes the number of time steps between training samples as an argument.',
   [('darts/models/forecasting/torch_forecasting_model.py', 1036, 1039)]),
  ('Yes, without refitting', 'historical_forecasts() and backtest() use the fitted model as it is when retrain=False.',
   [('darts/models/forecasting/forecasting_model.py', 729, 731)])),
 ('GluonTS 0.17.0', 'gh_gluonts', 'awslabs/gluonts/blob/v0.17.0/',
  ('Random origins', 'The default sampler draws on average one window per series at random (checked for DeepAR).',
   [('src/gluonts/torch/model/deepar/estimator.py', 226, 228), ('src/gluonts/transform/sampler.py', 129, 133)]),
  ('None', 'The estimator takes another sampler, but no argument for the spacing.', [('src/gluonts/torch/model/deepar/estimator.py', 139, 140)]),
  ('Yes', 'make_evaluation_predictions() takes a trained predictor and any dataset and does not refit.', [('src/gluonts/evaluation/backtest.py', 44, 54)])),
 ('Granite TSFM 0.3.12', 'gh_granite', 'ibm-granite/granite-tsfm/blob/v0.3.12/',
  ('Every origin', 'get_datasets() uses stride 1 by default.', [('tsfm_public/toolkit/time_series_preprocessor.py', 954, 957)]),
  ('stride', 'The stride is an argument and applies to training, validation and test data.',
   [('tsfm_public/toolkit/time_series_preprocessor.py', 986, 987), ('tsfm_public/toolkit/dataset.py', 618, 618)]),
  ('No backtest', 'The package has no backtest function. (Search the package folder tsfm_public for "backtest" and "cross_val".)', [])),
 ('MLForecast 1.1.0', 'gh_mlforecast', 'Nixtla/mlforecast/blob/v1.1.0/',
  ('Every time step', 'Every row without missing values is used for training.', [('mlforecast/core.py', 896, 900)]),
  ('None', 'preprocess() and fit() have no argument for the spacing of rows. (keep_last_n concerns the forecasting step only.)',
   [('mlforecast/forecast.py', 376, 392)]),
  ('No, refits first', 'cross_validation() always fits at its first window, on data before that window.', [('mlforecast/forecast.py', 1796, 1806)])),
 ('NeuralForecast 3.4.1', 'gh_neuralforecast', 'Nixtla/neuralforecast/blob/v3.4.1/',
  ('Random subset of all origins', 'Windows are taken at step_size=1 by default, and each training step draws a random subset of them (checked for NHITS).',
   [('neuralforecast/models/nhits.py', 274, 278), ('neuralforecast/common/_base_model.py', 1342, 1344), ('neuralforecast/common/_base_model.py', 2448, 2460)]),
  ('step_size', 'The constructor of the model takes the step between training windows.', [('neuralforecast/models/nhits.py', 218, 218)]),
  ('Yes, with a fitted model', 'cross_validation(use_fitted=True) evaluates the fitted model on the data passed, without retraining.', [('neuralforecast/core.py', 2604, 2608)])),
 ('Prophet 1.6.0', 'gh_prophet', 'facebook/prophet/blob/v1.6.0/',
  ('No windows', 'The model is fitted to all rows of the history at once, one row per time stamp.', [('python/prophet/forecaster.py', 1425, 1428)]),
  ('None', 'There are no training windows, so there is nothing to space.', []),
  ('No, refits first', 'cross_validation() fits a copy of the model on the data up to each cutoff.', [('python/prophet/diagnostics.py', 313, 322)])),
 ('skforecast 0.28.0', 'gh_skforecast', 'skforecast/skforecast/blob/v0.28.0/',
  ('Every time step', 'Every row after the first window_size observations is used for training.', [('docs/faq/how-forecasters-create-training-matrices.md', 58, 58)]),
  ('None', 'The forecaster has no argument for the spacing of rows. (weight_func can give rows a weight of zero.)', [('skforecast/recursive/_forecaster_recursive.py', 120, 124)]),
  ('Yes, documented', 'The user guide has a section on backtesting with the data used for training, and says that this can help to identify overfitting or underfitting.',
   [('docs/user_guides/backtesting.ipynb', 4615, 4619)])),
 ('sktime 1.3.0', 'gh_sktime', 'sktime/sktime/blob/v1.3.0/',
  ('Every time step', 'make_reduction() turns the series into a table with one row per sliding window.', [('sktime/forecasting/compose/_reduce.py', 1628, 1630)]),
  ('None in make_reduction', 'make_reduction() has no argument for the spacing. Two model wrappers have one: NeuralForecastDilatedRNN (step_size) and ESRNNForecaster (stride).',
   [('sktime/forecasting/compose/_reduce.py', 1617, 1625), ('sktime/forecasting/neuralforecast.py', 1298, 1299), ('sktime/forecasting/es_rnn.py', 93, 94)]),
  ('Yes, without updating', 'update_predict(update_params=False) plays the fitted forecaster through the series passed, starting before its first point.',
   [('sktime/forecasting/base/_base.py', 1302, 1305), ('sktime/forecasting/base/_base.py', 2544, 2546)])),
 ('TimeGPT client 0.9.0', 'gh_nixtla', 'Nixtla/nixtla/blob/v0.9.0/',
  ('Not documented', 'The documentation of fine-tuning does not say how the server draws training windows.', [('timegpt-docs/forecasting/fine-tuning/steps.mdx', 16, 19)]),
  ('None', 'The request has fields for steps, depth, loss and model, but none for windows.', [('nixtla/_payloads.py', 244, 247)]),
  ('Yes, with a saved model', 'cross_validation() accepts a model that was fine-tuned and saved before.', [('CHANGELOG.md', 44, 46)])),
 ('TimesFM 3.0.2, example', 'gh_timesfm', 'google-research/timesfm/blob/v3.0.2/timesfm-forecasting/examples/finetuning/',
  ('Random origins', 'The official example draws random windows from the series.', [('timesfm-forecasting/examples/finetuning/README.md', 69, 72)]),
  ('None', 'The example script has no argument for the spacing of windows.', [('timesfm-forecasting/examples/finetuning/finetune_lora.py', 412, 422)]),
  ('No backtest', 'The package has no backtest function. (Search src/ for "backtest" and "cross_val". The folder v1/experiments has a pipeline for a baseline model only.)', [])),
 ('TiRex 1.4.2', 'gh_tirex', 'NX-AI/tirex/blob/v1.4.2/',
  ('No public fine-tuning', 'Fine-tuning is offered as a commercial service only.', [('docs/content/getting-started/faqs.md', 50, 52)]),
  ('None', 'Not applicable without public fine-tuning.', []),
  ('No backtest', 'The evaluation guide defines metrics only.', [('docs/content/how-to/evaluation.md', 5, 9)])),
 ('Toto 0.2.0', 'gh_toto', 'DataDog/toto/blob/v2.0.0/',
  ('Random origins', 'The training sampler draws windows at random.', [('toto/data/datamodule/finetune_datamodule.py', 215, 217)]),
  ('None', 'The data settings have no spacing.', [('toto/scripts/configs/finetune_config.yaml', 12, 20)]),
  ('No, reserved split', 'evaluate_model() scores the last tenth of each series, which the fine-tuning split keeps for testing.',
   [('toto/evaluation/fev/evaluate.py', 20, 20), ('toto/evaluation/fev/evaluate.py', 258, 260), ('toto/evaluation/fev/evaluate.py', 266, 270)])),
 ('Uni2TS 2.0.0', 'gh_uni2ts', 'SalesforceAIResearch/uni2ts/blob/2.0.0/',
  ('Every origin', 'The builder for fine-tuning data uses distance=1 by default.', [('src/uni2ts/data/builder/simple.py', 432, 438)]),
  ('distance', 'distance sets the step from one window to the next.', [('src/uni2ts/transform/crop.py', 180, 181)]),
  ('Yes', 'The evaluation takes a fixed checkpoint and a dataset with any offset.', [('src/uni2ts/eval_util/data.py', 136, 148)])),
]
STUDIES = [
 ('S1', 'Aliullah', 'arXiv 2610.28200v2, 2026', 'https://arxiv.org/html/2610.28200v2', 'one fixed origin (low confidence)',
  'Does the stride of 96 hours describe the training windows, the evaluation windows or both? If the text leaves it open, the code has to be "not stated".',
  [('Sec. II-A', 'The experiments use a context length of 2048 hours, matching the initial Chronos-2 pretraining context [7], together with a 96-hour forecast horizon and a stride of 96.'),
   ('Sec. III-D, on the evaluation', 'using a fixed 2048-hour context, a 96-hour forecast horizon, and a 96-hour stride')]),
 ('S2', 'Marchesi et al.', 'Energies 18(23), 6269, 2025', 'https://www.mdpi.com/1996-1073/18/23/6269', 'one fixed origin (medium confidence)',
  'Does the shift of 24 steps, stated in the paragraph on zero-shot inference, also describe the windows used for fine-tuning? The paragraph on fine-tuning says only that the training window shifts daily.',
  [('Sec. 2.4, zero-shot paragraph', 'we adopted a common sliding window approach with a shift of 24 (i.e., 24 hourly) steps.'),
   ('Sec. 2.4, fine-tuning paragraph', 'the training data window shifts daily according to the day-ahead forecasting framework')]),
 ('S3', 'Chomon et al.', 'arXiv 2606.07014v1, 2026', 'https://arxiv.org/html/2606.07014v1', 'one fixed origin (high confidence)',
  'Does each of the 24 hourly models have one training row per day, with inputs known at one time of day?',
  [('Sec. 5.1', 'We estimate 24 separate hourly models for each bidding zone (BZN).'),
   ('Sec. 3', 'All the timescales are strictly synchronized with CET/CEST, and the data is processed in daily updates.'),
   ('Sec. 4.2', 'The market participants for each bidding zone submit orders (bids and offers) within the gate closure at 12:00 CET')]),
 ('S4', 'Lipiecki et al.', 'arXiv 2508.11372v2, 2025', 'https://arxiv.org/html/2508.11372v2', 'one fixed origin (high confidence)',
  'Does each model have one training row per day? The first window has 1,092 days and gives 1,085 rows.',
  [('Sec. 3', 'The first 1092 days (until 31.12.2020) are the initial training window.'),
   ('Sec. 3', 'this corresponds to 1092-7=1085 data points for training'),
   ('Sec. 4.1', 'using a 3-year window of past values; each day the window is rolled forward by one day')]),
]


def tex(s):
    s = s.replace('\\', '\x00')
    for a, b in (('&', r'\&'), ('%', r'\%'), ('$', r'\$'), ('#', r'\#'), ('_', r'\_'), ('{', r'\{'), ('}', r'\}'), ('~', r'\textasciitilde{}'), ('^', r'\textasciicircum{}')):
        s = s.replace(a, b)
    return s.replace('\x00', r'\textbackslash{}')


def plain(line, notebook):
    if notebook:
        line = re.sub(r'^\s*"(.*?)(\\n)?",?$', r'\1', line).replace('\\"', '"')
    for a, b in (('\u2019', "'"), ('\u2018', "'"), ('\u201c', '"'), ('\u201d', '"'), ('\u2013', '-'), ('\u2014', '-'), ('\t', '    ')):
        line = line.replace(a, b)
    return re.sub(r'[^\x20-\x7e]', '', line)


def url(base, path, a, b, prefix=''):
    q = '?plain=1' if path.endswith(('.md', '.ipynb', '.mdx')) else ''
    return f'{GH}{base}{path}{q}#L{a}' + (f'-L{b}' if b > a else '')


def snippet(folder, path, a, b):
    lines = (SRC / folder / path).read_text(errors='replace').splitlines()
    assert b <= len(lines), (path, b, len(lines))
    got = [plain(x, path.endswith('.ipynb')) for x in lines[a - 1:b]]
    pad = min((len(x) - len(x.lstrip()) for x in got if x.strip()), default=0)
    return [(a + i, x[pad:]) for i, x in enumerate(got)]


BOX = r'\par\smallskip\noindent$\square$ holds\quad$\square$ does not hold\quad$\square$ unsure\hfill Comment: \rule{0.52\linewidth}{0.3pt}\par\medskip'
rows, body = [], []


def item(code, head, claim, links, listing):
    rows.append([code, head, claim, ' '.join(links), '', '', '', ''])
    body.append(rf'\needspace{{7\baselineskip}}\noindent\textbf{{{code}\enspace {tex(head)}}}\enspace {tex(claim)}\par')
    for link, lines in listing:
        if link:
            shown = link.split('/blob/')[-1].split('/', 1)[1] if '/blob/' in link else link
            body.append(rf'\noindent\href{{{link.replace("#", chr(92) + "#").replace("%", chr(92) + "%")}}}{{\footnotesize\ttfamily\seqsplit{{{tex(shown)}}}}}')
        if lines:
            body.append('\\begin{lstlisting}\n' + '\n'.join(f'{n:>5}  {x}' for n, x in lines) + '\n\\end{lstlisting}')
    body.append(BOX)


AUDIT = Path('/home/malzn/sense-energy/results/experiments/icml_comparison/practice/audit')
SIGNS = {'\u2019': "'", '\u2018': "'", '\u201c': '"', '\u201d': '"', '\u2013': '-', '\u2014': '-', '\u03b7': 'eta ', '\u00d7': 'x', '\u2212': '-', '\u00a0': ' '}


def ascii_only(s):
    for a, b in SIGNS.items():
        s = s.replace(a, b)
    s = re.sub(r'\s+', ' ', s).strip()
    assert s.isascii(), s
    return s


papers = [r for r in csv.DictReader((AUDIT / 'papers.csv').open()) if r['train_origin'] == 'not_stated']
tutorials = [r for r in csv.DictReader((AUDIT / 'tutorials.csv').open()) if r['in_counts'] == 'yes' and r['train_origin'] == 'not_stated']
assert (len(papers), len(tutorials)) == (11, 12)
for letter, found, who, look in (('P', papers, 'first_author', 'Does the paper say where its training windows start or how far apart they are?'),
                                 ('T', tutorials, 'publisher', 'Does the page itself say where its training windows start or how far apart they are? What the library does by default does not count.')):
    body.append(rf'\subsection*{{{"Studies" if letter == "P" else "Tutorials"}}}' + '\n' + look + r'\par\medskip')
    for k, r in enumerate(found, 1):
        code, head = f'{letter}{k}', f'{ascii_only(r[who])}, {ascii_only(r["title"])}, {r["date"].split(" ")[0].strip("-")}'
        where = r['origin_where'].replace(' (closest statement)', '')
        rows.append([code, head, f'Coded as not stated ({r["confidence"]} confidence). {look} Closest statement found: "{ascii_only(r["origin_quote"])}" ({ascii_only(where)})', r['url'], '', '', '', ''])
        body.append(rf'\needspace{{6\baselineskip}}\noindent\textbf{{{code}\enspace {tex(head)}}}. \href{{{r["url"].replace("%", chr(92) + "%").replace("#", chr(92) + "#")}}}{{\footnotesize\ttfamily\seqsplit{{{tex(r["url"])}}}}}\par\noindent '
                    rf'Closest statement found ({tex(ascii_only(where))}): ``{tex(ascii_only(r["origin_quote"]))}\,\textquotedblright')
        body.append(r'\par\smallskip\noindent$\square$ not stated\quad$\square$ stated\quad$\square$ unsure\hfill Where, and what: \rule{0.42\linewidth}{0.3pt}\par\medskip')
silent = '\n'.join(body); body.clear()

for code, who, where, link, coded, look, quotes in STUDIES:
    rows.append([code, f'{who}, {where}', f'Coded as {coded}. {look}', link, '', '', '', ''])
    body.append(rf'\needspace{{9\baselineskip}}\noindent\textbf{{{code}\enspace {tex(who)}}}, {tex(where)}. \href{{{link}}}{{\footnotesize\ttfamily {tex(link)}}}\par\noindent Coded as {tex(coded)}. {tex(look)}\par')
    body.append(r'\begin{itemize}[nosep,leftmargin=1.2em]' + ''.join(rf'\item {tex(sec)}: ``{tex(q)}\,\textquotedblright' for sec, q in quotes) + r'\end{itemize}')
    body.append(r'\par\smallskip\noindent$\square$ one fixed origin\quad$\square$ not stated\quad$\square$ other\hfill Comment: \rule{0.42\linewidth}{0.3pt}\par\medskip')
studies = '\n'.join(body); body.clear()

for i, (name, folder, base, *cells) in enumerate(LIBS, 1):
    body.append(rf'\subsection*{{L{i}\enspace {tex(name)}}}')
    for letter, column, (cell, claim, refs) in zip('abc', (W, P, B), cells):
        listing = []
        for path, a, b in refs:
            shown = path.split('timesfm-forecasting/examples/finetuning/')[-1] if folder == 'gh_timesfm' else path
            listing.append((url(base, shown, a, b), snippet(folder, path, a, b)))
        item(f'L{i}{letter}', f'{column}: {cell}.', claim, [k for k, _ in listing], listing)
libs = '\n'.join(body); body.clear()

auto = SRC / 'gh_neuralforecast/neuralforecast/auto.py'
tree = ast.parse(auto.read_text())
count = []
for c in tree.body:
    if isinstance(c, ast.ClassDef) and any(ast.unparse(b) == 'BaseAuto' for b in c.bases):
        hit = [n.lineno for n in ast.walk(c) if isinstance(n, ast.Assign) and ast.unparse(n) == "config['step_size'] = tune.choice([1, h])"]
        assert len(hit) <= 1
        count.append((c.name, c.lineno, hit[0] if hit else None))
yes = sum(h is not None for *_, h in count)
assert (len(count), yes) == (36, 30)
NF = GH + 'Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/auto.py'
rows.append(['N1', 'NeuralForecast 3.4.1, automatic models', f'{yes} of {len(count)} classes try a window spacing equal to the horizon in their default search', NF, '', '', '', ''])
third = 12
cols = [count[k:k + third] for k in range(0, 36, third)]
table = r'\begin{tabular}{@{}lr@{\qquad}lr@{\qquad}lr@{}}\toprule Class & Line & Class & Line & Class & Line\\\midrule ' + ''.join(
    ' & '.join(rf'\texttt{{{c[k][0]}}} & ' + (rf'\href{{{NF}\#L{c[k][2]}}}{{{c[k][2]}}}' if c[k][2] else 'none') for c in cols) + r'\\' for k in range(third)) + r'\bottomrule\end{tabular}'

(OUT / 'audit_check.tex').write_text(r'''\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[margin=2.1cm]{geometry}
\usepackage{amssymb,booktabs,listings,enumitem,needspace,seqsplit,microtype,textcomp,mathptmx}
\usepackage[hidelinks]{hyperref}
\usepackage{xcolor}
\hypersetup{colorlinks=true,urlcolor=blue!55!black,linkcolor=black,pdftitle={Check sheet for the audit in Appendix M}}
\lstset{basicstyle=\ttfamily\scriptsize,breaklines=true,columns=fullflexible,keepspaces=true,backgroundcolor=\color{black!4},frame=none,xleftmargin=2pt,aboveskip=3pt,belowskip=3pt,breakindent=3em,showstringspaces=false,upquote=true}
\setlength{\parindent}{0pt}\setlength{\parskip}{3pt}\sloppy
\begin{document}
{\Large\bfseries Check sheet for the audit in Appendix M}\par\smallskip
Paper: \emph{In-Sample Backtests Can Hide the Value of Waiting: Optimism Depends on the Input}\par\medskip
Checked by: \rule{6cm}{0.3pt}\hfill Date: \rule{4cm}{0.3pt}\par\bigskip

An AI agent coded the studies, tutorials and libraries once. This sheet lets a person check the claims that the paper takes from this. In Parts 2 to 4, each claim stands next to the source lines behind it, and the links open the same lines at the release that was read. Part 1 is about something missing, so the text itself has to be searched. The words \emph{stride}, \emph{step}, \emph{window}, \emph{sliding}, \emph{sample} and \emph{origin} find most passages. Please tick one box per claim. The file \texttt{audit\_check.csv} has the same rows with empty columns, if typing is easier.

\begin{itemize}[nosep,leftmargin=1.2em]
\item Part 1 has the 11 studies and 12 tutorials coded as not stating their training origins. These counts are in the discussion.
\item Part 2 has the four studies coded as training at one fixed origin (text and table in Appendix~M).
\item Part 3 has the 15 libraries, with three claims each, in the order of the table of libraries.
\item Part 4 has the count of automatic models in NeuralForecast, which is in the introduction.
\end{itemize}

\textbf{What depends on the answers.} The discussion says that the text of 11 of 30 studies and 12 of 16 tutorials does not state the training origins (Part~1), and recommends reporting them. If an item states them, the count and the table in Appendix~M have to change. Appendix~M says that four of the 30 studies are coded as training at one fixed origin. Two of them have one training row per day (S3 and S4). The other two give a spacing without saying that it holds for the training windows (S1 and S2). The introduction says that nine of 15 libraries can score a model on its training dates and that none warns about it (claims c), and that the search of 30 of 36 models in NeuralForecast offers the forecast horizon as a spacing (N1). The discussion says that 12 of 15 libraries train on random or on all origins by default (claims a). Appendix~M also counts the four libraries that let the user space training windows (claims b).

\section*{Part 1. Studies and tutorials coded as not stating their training origins}
The rule was: \emph{fixed} if the text defines the training samples by day or week with one issue time (one window or one set of rows per day, a stride of a day, or inputs known at one daily gate), \emph{sliding} if windows start at every step or at random, and \emph{not stated} otherwise. A training origin is never inferred from the task.\par\medskip
''' + silent + r'''
\section*{Part 2. Studies coded as training at one fixed origin}
''' + studies + r'''
\section*{Part 3. Libraries}
''' + libs + r'''
\section*{Part 4. Automatic models in NeuralForecast 3.4.1}
\textbf{N1\enspace } ''' + f'{yes} of the {len(count)}' + r''' classes in \href{''' + NF + r'''}{\texttt{neuralforecast/auto.py}} that search over settings try a window spacing equal to the forecast horizon, as one of two values. The numbers are the lines with \texttt{config["step\_size"] = tune.choice([1, h])}.\par\medskip
''' + table + r'''
\par\medskip To count again: \texttt{grep -c 'config\textbackslash["step\_size"\textbackslash] = tune.choice(\textbackslash[1, h\textbackslash])' neuralforecast/auto.py} gives 30, and \texttt{grep -c 'class Auto.*(BaseAuto)' neuralforecast/auto.py} gives 36.
''' + BOX + r'''
\end{document}
''')
with open(OUT / 'audit_check.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['id', 'item', 'claim', 'links', 'answer (holds / does not hold / unsure)', 'comment', 'checked_by', 'date'])
    w.writerows(rows)
print(len(rows), 'claims')
