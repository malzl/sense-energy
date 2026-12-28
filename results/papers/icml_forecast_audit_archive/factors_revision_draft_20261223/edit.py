"""edit(path, pairs): exact replacements; a pair may match with single or doubled backslashes (raw and plain strings in the builders)."""
def edit(p, pairs):
    s = open(p).read()
    for a, b in pairs:
        if s.count(a) != 1:
            a, b = a.replace("\\", "\\\\"), b.replace("\\", "\\\\")
        assert s.count(a) == 1, (p[-24:], s.count(a), a[:100])
        s = s.replace(a, b)
    open(p, "w").write(s)
