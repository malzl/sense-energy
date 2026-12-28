class Doc:
    def __init__(self, path):
        self.path, self.s = path, open(path).read()

    def sub(self, old, new, n=1):
        assert self.s.count(old) == n, (self.path[-20:], self.s.count(old), old[:100])
        self.s = self.s.replace(old, new)

    def para(self, start, new):
        assert self.s.count(start) == 1, (self.path[-20:], self.s.count(start), start[:100])
        a = self.s.index(start)
        b = self.s.find('\n\n', a)
        b = len(self.s) if b < 0 else b
        self.s = self.s[:a] + new.strip('\n') + self.s[b:]

    def save(self):
        open(self.path, 'w').write(self.s)
