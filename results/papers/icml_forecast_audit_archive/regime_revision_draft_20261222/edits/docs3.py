import sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
D = '/tmp/claude-1018/s/533246995823/scratchpad/draft/docs/'
r = Doc(D + 'practice_README.md.in')
r.sub('| Figure {fig:transfer}, Table {tab:layout}, Appendix {app:ridge} | `ridge.py`, `saved_curves.py` | `ridge_*.csv`, `saved_curves_*.csv`, `positions.csv` |',
      '| Figure {fig:transfer}, Table {tab:layout}, Appendix {app:ridge} | `ridge.py`, `saved_curves.py` | `ridge_*.csv`, `saved_curves_*.csv`, `positions.csv` |\n'
      '| Proposition 1, Table {tab:terms} | `ridge_terms.py` | `ridge_terms_*.csv` |')
r.sub('| Tables {tab:audit} and {tab:libraries} | |', '| Appendix {app:example}, Table {tab:example} | `library_example.py`, `library_report.py` | `library.csv`, `library_searches.csv` |\n| Tables {tab:audit} and {tab:libraries} | |')
r.sub('nice python -B ridge.py uci\n', 'nice python -B ridge.py uci\nnice python -B ridge_terms.py uci\n')
r.sub('`saved_curves.py` and `site_rules.py` use the fits', '''The example in an unmodified library needs an environment of its own and no GPU. NeuralForecast 3.4.1 asks for PyTorch 2.9.1 or later, and its default search stops with PyTorch 2.16, so we used 2.9.1. The example reads the load file of the confirmation.

```bash
python3.11 -m venv nf && nf/bin/pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu && nf/bin/pip install neuralforecast==3.4.1 pyarrow
export RAY_USAGE_STATS_ENABLED=0 RAY_FOLDER=/a/short/path CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2
nice nf/bin/python -B library_example.py search 1 2 3 4 5 6 7 8 9 10     # about an hour on six processors
nice nf/bin/python -B library_example.py fit 1 2 3 4 5 6 7 8 9 10
nice python -B library_report.py
```

`saved_curves.py` and `site_rules.py` use the fits''')
r.save()
