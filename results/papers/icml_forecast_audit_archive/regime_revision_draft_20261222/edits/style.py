"""Rough style check of the main text: sentence lengths, contrasts, openings, repeated words."""
import re, sys, collections
s = open('/tmp/claude-1018/s/533246995823/scratchpad/draft/paper/' + (sys.argv[1] if len(sys.argv) > 1 else 'main.tex')).read()
s = s[s.index(r'\begin{abstract}'):] if 'begin{abstract}' in s else s
s = s.split(r'\section*{Impact')[0]
s = re.sub(r'(?s)\\begin\{(table\*?|figure\*?|equation|align)\}.*?\\end\{\1\}', '', s)
s = re.sub(r'\\cite[pt]?(\[[^]]*\])*\{[^}]*\}|\\label\{[^}]*\}|\\ref\{[^}]*\}|\\eqref\{[^}]*\}', '', s)
s = re.sub(r'\\(emph|textbf|paragraph|section|subsection|pend)\{([^}]*)\}', r'\2. ' if False else r'\2', s)
paras = [re.sub(r'\s+', ' ', p).strip() for p in s.split('\n\n') if len(p) > 80]
sent = [x for p in paras for x in re.split(r'(?<=[.?!]) (?=[A-Z$\\])', p)]
n = [len(x.split()) for x in sent]
print('sentences', len(sent), 'mean words', round(sum(n) / len(n), 1), 'over 35:', sum(k > 35 for k in n))
for pat in (r'\bnot [^.;,]{3,60}\bbut\b', r'\brather than\b', r'—|--- ', r'\bThis (means|shows|suggests|is)\b', r', which\b', r'\bwhereas\b', r'\bhowever\b', r'\btherefore\b', r'\bthus\b', r'; '):
    m = [x for x in sent if re.search(pat, x, re.I)]
    print(f'{pat:40s}', len(m), '|', ' || '.join(x[:90] for x in m[:3]))
print('openings', collections.Counter(' '.join(x.split()[:1]) for x in sent).most_common(14))
print('longest:'); [print('  ', len(x.split()), x[:260]) for x in sorted(sent, key=lambda x: -len(x.split()))[:6]]
