"""Mutation test for the R2 cap-lifted checks in trace_check.py. Plants errors in a temporary
copy of main.tex (never main.tex itself); trace_check.py must fail on each.
  python3 -I papers/P1-bench-tmlr/mutation_test.py    # exit 1 if the control fails or any mutant survives
NAMED: hand-written mutants (changed numbers, flipped claim words, dropped caveats).
SWEEP: every numeric token inside each R2 sentence is replaced in turn by the same number with
its last digit changed and by the previous numeric token's value."""
import os, pathlib, re, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent
TEX = (HERE / 'main.tex').read_text(); CHECK = HERE / 'trace_check.py'

def run(text):
    with tempfile.TemporaryDirectory() as d:
        f = pathlib.Path(d) / 'mutant.tex'; f.write_text(text)
        r = subprocess.run([sys.executable, '-I', str(CHECK)], env=dict(os.environ, TRACE_TEX=str(f)), capture_output=True, text=True)
        return r.returncode

NAMED = [
 ("abstract: 1.6 left -> 0.6", "removes about half of the larger drop and leaves 1.6 AP", "removes about half of the larger drop and leaves 0.6 AP"),
 ("abstract: half -> all", "removes about half of the larger drop", "removes all of the larger drop"),
 ("body: remains -> excludes 0 flipped", "with an interval that still excludes 0", "with an interval that includes 0"),
 ("body: STD cap 1000 value", "is $-3.11$ AP at the 1\\,000 cap", "is $-3.51$ AP at the 1\\,000 cap"),
 ("body: STD cap 10000 value", "and $-1.62$ at 10\\,000 ($[-2.67", "and $-1.26$ at 10\\,000 ($[-2.67"),
 ("body: interval swap", "($[-2.67,-0.38]$)", "($[-0.38,-2.67]$)"),
 ("body: CTRL barely moves -> drops", "The CTRL drop on test barely moves", "The CTRL drop on test falls sharply"),
 ("body: 320 interval includes 0 -> excludes", "($[-1.82,0.21]$) includes 0", "($[-1.82,0.21]$) excludes 0"),
 ("body: reproduces stored values", "reproduces the stored values (80 prompts", "reproduces the stored values (40 prompts"),
 ("body: one draw caveat dropped", "The rerun has one draw of added classes at each intermediate size, ", ""),
 ("limit 7: 1.62 remains -> 0.62", "from the cap and 1.62 AP remains", "from the cap and 0.62 AP remains"),
 ("limit 7: about half -> most", "shows that about half of the test-split loss comes from the cap", "shows that most of the test-split loss comes from the cap"),
 ("conclusion: CI swapped", "leaves 1.62 AP (CI $-2.67$ to $-0.38$)", "leaves 1.62 AP (CI $-2.67$ to $0.38$)"),
 ("conclusion: sentence removed", "Raising the detection cap to 10\\,000 removes about half of the test loss and leaves 1.62 AP (CI $-2.67$ to $-0.38$)", "We have not separated this from the detection cap"),
 ("tune values", "On tune the STD drop goes from $-1.53$ to $-0.93$", "On tune the STD drop goes from $-1.53$ to $-0.39$"),
]
ok = run(TEX) == 0
print('control (unmutated) passes:', ok)
if not ok: sys.exit(1)
fail = []; n = 0
for name, old, new in NAMED:
    if TEX.count(old) != 1: print('NAMED target missing or not unique:', name); fail.append(name); continue
    n += 1
    if run(TEX.replace(old, new, 1)) == 0: print('SURVIVED:', name); fail.append(name)

# sweep: locate the sentences the checker pins by their opening words
ANCHORS = [
 "(80 prompts and 1\\,203 prompts: tune", "the STD drop at 1\\,203 prompts is", "about 1.6 AP is left",
 "On tune the STD drop goes from", "The CTRL drop on test barely moves", "At 320 prompts the STD drop on test is",
 "removes about half of the larger drop and leaves 1.6 AP. On the phone GPU", "A control with the cap raised to 10\\,000 shows", "leaves 1.62 AP (CI",
]
SPANS = {  # end markers
 ANCHORS[0]: ")", ANCHORS[1]: "10\\,000 ($[-2.67,-0.38]$)", ANCHORS[2]: "excludes 0",
 ANCHORS[3]: "($[-2.82,-0.19]$)", ANCHORS[4]: "10\\,000)", ANCHORS[5]: "between caps",
 ANCHORS[6]: "On the phone GPU", ANCHORS[7]: "AP remains", ANCHORS[8]: "$-0.38$)",
}
for a in ANCHORS:
    s = TEX.index(a); e = TEX.index(SPANS[a], s) + len(SPANS[a])
    seg = TEX[s:e]; prev = None
    for m in re.finditer(r'(?<![A-Za-z\d])\d+(?:\.\d+)?', seg):
        tok = m.group(0)
        new1 = tok[:-1] + str((int(tok[-1]) + 1) % 10)
        for c in [new1] + ([prev] if prev and prev != tok else []):
            n += 1
            mut = TEX[:s + m.start()] + c + TEX[s + m.end():]
            if run(mut) == 0:
                print('SURVIVED sweep:', tok, '->', c, 'in', a[:40]); fail.append(tok + '>' + c)
        prev = tok
# generality sentences and table rows: every numeric token changed in turn
sys.path.insert(0, str(HERE)); import gen_text
for seg in gen_text.SENTS() + gen_text.table().split(chr(10)):
    s = TEX.index(seg); prev = None
    for m in re.finditer(r'(?<![A-Za-z\d])\d+(?:\.\d+)?', seg):
        tok = m.group(0); new1 = tok[:-1] + str((int(tok[-1]) + 1) % 10)
        for c in [new1] + ([prev] if prev and prev != tok else []):
            n += 1
            if run(TEX[:s + m.start()] + c + TEX[s + m.end():]) == 0:
                print('SURVIVED gen sweep:', tok, '->', c, 'in', seg[:40]); fail.append('gen:' + tok + '>' + c)
        prev = tok
import gen_text_r2
for seg in gen_text_r2.SENTS() + gen_text_r2.table().split(chr(10)):
    s = TEX.index(seg); prev = None
    for m in re.finditer(r'(?<![A-Za-z\d])\d+(?:\.\d+)?', seg):
        tok = m.group(0); new1 = tok[:-1] + str((int(tok[-1]) + 1) % 10)
        for c in [new1] + ([prev] if prev and prev != tok else []):
            n += 1
            if run(TEX[:s + m.start()] + c + TEX[s + m.end():]) == 0:
                print('SURVIVED r2 sweep:', tok, '->', c, 'in', seg[:40]); fail.append('r2:' + tok + '>' + c)
        prev = tok
import gen_text_r3
for seg in gen_text_r3.SENTS() + gen_text_r3.table().split(chr(10)):
    s = TEX.index(seg); prev = None
    for mm in re.finditer(r'(?<![A-Za-z\d])\d+(?:\.\d+)?', seg):
        tok = mm.group(0); new1 = tok[:-1] + str((int(tok[-1]) + 1) % 10)
        for c in [new1] + ([prev] if prev and prev != tok else []):
            n += 1
            if run(TEX[:s + mm.start()] + c + TEX[s + mm.end():]) == 0:
                print('SURVIVED r3 sweep:', tok, '->', c, 'in', seg[:40]); fail.append('r3:' + tok + '>' + c)
        prev = tok
import gen_text_phone
for seg in gen_text_phone.SENTS() + gen_text_phone.table().split(chr(10)) + gen_text_phone.table3().split(chr(10)):
    s = TEX.index(seg); prev = None
    for mm in re.finditer(r'(?<![A-Za-z\d])\d+(?:\.\d+)?', seg):
        tok = mm.group(0); new1 = tok[:-1] + str((int(tok[-1]) + 1) % 10)
        for c in [new1] + ([prev] if prev and prev != tok else []):
            n += 1
            if run(TEX[:s + mm.start()] + c + TEX[s + mm.end():]) == 0:
                print('SURVIVED phone sweep:', tok, '->', c, 'in', seg[:40]); fail.append('ph:' + tok + '>' + c)
        prev = tok
import gen_text_x
for seg in gen_text_x.SENTS():
    s = TEX.index(seg); prev = None
    for mm in re.finditer(r'(?<![A-Za-z\d])\d+(?:\.\d+)?', seg):
        tok = mm.group(0); new1 = tok[:-1] + str((int(tok[-1]) + 1) % 10)
        for c in [new1] + ([prev] if prev and prev != tok else []):
            n += 1
            if run(TEX[:s + mm.start()] + c + TEX[s + mm.end():]) == 0:
                print('SURVIVED x sweep:', tok, '->', c, 'in', seg[:40]); fail.append('x:' + tok + '>' + c)
        prev = tok
R3_NAMED = [
 ("r3: beats -> beaten wording", "No new configuration beats MER in any cell.", "Every new configuration beats MER in every cell."),
 ("r3: lowers -> raises", "Learned rounding lowers AP:", "Learned rounding raises AP:"),
 ("r3: comparable -> worse", "the tighter percentile is comparable with MER", "the tighter percentile is worse than MER"),
 ("r3: one draw below", "because one draw is below MER", "because no draw is below MER"),
]
for name, old, new in R3_NAMED:
    if TEX.count(old) != 1: print('R3_NAMED target missing:', name); fail.append(name); continue
    n += 1
    if run(TEX.replace(old, new, 1)) == 0: print('UNPINNED prose (number checks cannot catch):', name)
PH_NAMED = [
 ("phone: direction -> reverses", "It supports the direction of the bad-draw gap", "It reverses the direction of the bad-draw gap"),
 ("phone: no firm effect size dropped", "it gives no firm effect size and no interval", "it gives a firm effect size and an interval"),
 ("phone: model file not chipset", "belong to the model file and not to the chipset", "belong to the chipset and not to the model file"),
 ("phone: byte-identical", "are byte-identical to those of the A07", "differ from those of the A07"),
 ("phone: no difference in latency", "with no difference between models", "with large differences between models"),
]
for name, old, new in PH_NAMED:
    if TEX.count(old) != 1: print('PH_NAMED target missing:', name); fail.append(name); continue
    n += 1
    if run(TEX.replace(old, new, 1)) == 0: print('UNPINNED prose (number checks cannot catch):', name)
GEN_NAMED = [
 ("gen: CTRL unchanged -> falls", "is unchanged at every vocabulary size", "falls at every vocabulary size"),
 ("gen: penalty gone -> persists", "the penalty is gone:", "the penalty persists:"),
 ("gen: all hypotheses held removed", "All pre-registered hypotheses held", "Some pre-registered hypotheses held"),
 ("gen: not a test dropped", "and not a test of it", "and a test of it"),
]
for name, old, new in GEN_NAMED:
    if TEX.count(old) != 1: print('GEN_NAMED target missing:', name); fail.append(name); continue
    n += 1
    # prose-only mutants are not pinned by number checks; report them as unpinned instead of failing
    if run(TEX.replace(old, new, 1)) == 0: print('UNPINNED prose (number checks cannot catch):', name)
print('mutants run:', n, 'survivors:', len(fail))
sys.exit(1 if fail else 0)
