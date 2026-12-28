import re, sys
sys.path.insert(0, '/tmp/claude-1018/s/533246995823/scratchpad/rev')
from doc import Doc
R = '/home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/'
g = Doc(R + 'grid_view.py')
g.sub('Each epoch draws a new origin', 'Each pass draws a new origin')
g.sub('Each date keeps the same forecast origin in every epoch.', 'Each date keeps the same forecast origin in every pass.', 4)
g.sub('Assignments stay fixed across epochs.', 'Assignments stay fixed across passes.')
g.sub('In each epoch the earlier 70%', 'In each pass the earlier 70%')
g.sub('uses the learning rate and epoch that minimised', 'uses the learning rate and the number of passes that minimised')
g.sub('Each target entered the loss once per epoch. We used one common rate and epoch per fold', 'Each target entered the loss once per pass. We used one common rate and number of passes per fold')
g.sub('<th>1 epoch</th><th>2 epochs</th><th>4 epochs</th><th>8 epochs</th><th>16 epochs</th>', '<th>1 pass</th><th>2 passes</th><th>4 passes</th><th>8 passes</th><th>16 passes</th>')
g.sub('decreases towards zero over 16 epochs.', 'decreases toward zero over 16 passes.')
g.sub('a fixed number of epochs.', 'a fixed number of passes.')
g.sub('within each group every epoch.', 'within each group in every pass.')
g.sub("as initial rate and epoch. '", "as initial rate and number of passes. '")
g.sub("rate(r.rate)+' at '+r.epoch", "rate(r.rate)+' after '+r.epoch")
g.sub("+' · epoch '+d.epoch+'</strong>", "+' · passes: '+d.epoch+'</strong>")
g.save()
D = '/tmp/claude-1018/s/533246995823/scratchpad/draft/docs/'
for name in ('README', 'domains_README', 'issue_times_README'):
    s = open(D + name + '.md.in').read()
    out = []
    for line in s.split('\n'):
        # leave file names, column names and code in backquotes or links alone
        parts = re.split(r'(`[^`]*`|\[[^\]]*\]\([^)]*\)|\{[^}]*\})', line)
        for i in range(0, len(parts), 2):
            parts[i] = (parts[i].replace('Common learning rate and number of epochs', 'Common learning rate and number of passes')
                        .replace('the epoch chosen by validation', 'the number of passes chosen by validation').replace('the common epoch', 'the common number of passes'))
            parts[i] = re.sub(r'\bepochs\b', 'passes', re.sub(r'\bepoch\b', 'pass', parts[i]))
        out.append(''.join(parts))
    new = '\n'.join(out)
    for a, b in zip(s.split('\n'), out):
        if a != b:
            k = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
            print(name, '|', b[max(0, k - 70):k + 110])
    open(D + name + '.md.in', 'w').write(new)
