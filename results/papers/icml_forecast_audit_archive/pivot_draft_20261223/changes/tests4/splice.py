"""Take test_paper.py of the installed draft, replace the functions of new_tests.py, apply the small edits below and write the new file."""
import ast
S="/tmp/claude-1018/s/533246995823/scratchpad/"
old=open(S+"draft3/replication/practice/test_paper.py").read(); new=open(S+"tests4/new_tests.py").read()
def functions(text):
    lines=text.splitlines(keepends=True); out={}
    for n in ast.parse(text).body:
        if isinstance(n,ast.FunctionDef): out[n.name]=(n.lineno-1,n.end_lineno,"".join(lines[n.lineno-1:n.end_lineno]))
    return lines,out
lines,have=functions(old); _,want=functions(new)
small={
 "test_ridge_terms":[('says(MAIN, rf"puts the share lost at midnight at {s[\'sum\']:.0f} and {u[\'sum\']:.0f}\\%, against {s.measured:.0f} and {u.measured:.0f}\\% measured")',
                      'says(MAIN, rf"puts the share lost at midnight at {s[\'sum\']:.0f}\\% in SENSE and {u[\'sum\']:.0f}\\% in Portugal, against {s.measured:.0f} and {u.measured:.0f}\\% measured")'),
                     ('    says(MAIN, r"the predicted bias is below 1\\% of the optimism at 16:30 (at most 3\\% measured")\n','')],
 "test_shares_of_dates":[('    """Section 5.5 and Appendix F.2: the bias of the dates trained at each origin, and of all dates, by the share trained at 16:30."""',
                          '    """The bias of the dates trained at each origin, and of all dates, by the share trained at 16:30."""'),
                         ('    says(MAIN, rf"each group still loses {lost[0].min():.0f} to {lost[0].max():.0f}\\% of its optimism at the other one")\n',''),
                         ('rf"offset each other and left {half[2]:.1f}\\%")','rf"the two offset each other and left {half[2]:.1f}\\%")')],
 "test_unbounded_gap":[('    """Appendix C.1: the difference','    """The difference')],
 "test_summed_rate":[('    """Figure 3a: optimism','    """Optimism'),
                     ('    says(MAIN, f"a falling rate gave {fall.min():.2f} to {fall.max():.2f} times the optimism of a constant one")\n',''),
                     ('    says(MAIN, f"for Chronos-2 only {c2[\'sense\']:.2f} and {c2[\'uci\']:.2f} times as much")\n','')],
 "test_gradient_estimates":[('''    says(MAIN, f"An estimate from the gradients of one fit was {pair.min():.1f} to {pair.max():.1f} times the measured bias for TimesFM~3.0 and T0~gamma and typically "
         f"{mid['bolt'].min():.0f} to {mid['bolt'].max():.0f} times for Chronos-Bolt Tiny")
''','    says(MAIN, "but it gives no reliable size")\n'),('    pair = pd.concat([t3, t0]).ratio\n','')],
}
out="".join(lines)
for name,(a,b,src) in have.items():
    if name in want: out=out.replace(src,want[name][2]); assert name not in small,name
    for x,y in small.get(name,()):
        assert src.count(x)==1,(name,x[:90]); assert out.count(x)==1,(name,out.count(x)); out=out.replace(x,y)
extra=[n for n in want if n not in have]
place={"test_accuracy_by_origin":"test_leads","test_eight_datasets_later":"test_reversed_decisions","test_predictions":"test_norm_term","test_audit":"test_norm_term"}
for n in extra:
    k=f"\ndef {place[n]}("; assert out.count(k)==1; out=out.replace(k,"\n"+want[n][2].rstrip("\n")+"\n\n"+k)
k='MODELS = ("bolt_tiny"'; assert out.count(k)==1
out=out.replace(k,'WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]\n'+k)
open(S+"draft4/replication/practice/test_paper.py","w").write(out)
print("replaced",len([n for n in want if n in have]),"added",extra)
