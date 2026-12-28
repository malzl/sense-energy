import sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
m = Doc("/tmp/claude-1018/s/533246995823/scratchpad/draft/paper/main.tex")
m.sub(" The estimate itself does not reveal which case applies, so it cannot replace held-out dates.", "")
m.sub("but its size was not reliable. For TimesFM~3.0", "but its size was unreliable. For TimesFM~3.0")
assert m.s.count("We chose these comparisons after earlier analyses of some of the data.") == 1
m.sub(" Most comparisons were chosen after earlier analyses of some of the data.", "")
m.save()
