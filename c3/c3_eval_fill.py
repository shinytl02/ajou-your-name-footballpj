# C3 끊긴 트랙 메우기 평가 (Colab, CPU로 충분 — 이미 저장된 추적 결과 txt만 씀, 검출기 다시 안 돌림)
# 0.7/0.7 결과(sweep_botsort_eval35/newtr70_m70_*)는 평가용 35개(SNMOT-116~150)만 있고 TUNE 14개가 없다.
# 그래서 35개를 반으로 나눠 교차로 쓴다: A(116~132)에서 고른 값 → B(133~150)에서 평가, 반대로도 한 번.
#   값은 프로그램이 고르는 쪽 점수(HOTA)로 자동 선택 → 평가 쪽 숫자를 보고 사람이 고르는 일이 없다.
# 보고: HOTA / DetA / AssA / IDF1 / IDSW. 실시간(fill_causal)과 '지연 k프레임 허용'(fill_interp)을 따로 적는다.

# ===== 셀 1: 준비 =====
# !pip install -q git+https://github.com/JonathonLuiten/TrackEval.git
import os, sys, glob, zipfile, contextlib, io
import numpy as np
for _n, _t in (('float', float), ('int', int), ('bool', bool)):       # TrackEval이 옛 numpy 이름을 씀
    if not hasattr(np, _n): setattr(np, _n, _t)
from google.colab import drive
if not os.path.exists('/content/real_drive/MyDrive'):
    drive.mount('/content/real_drive')
REPO = '/content/wdp'
sys.path.insert(0, REPO + '/c3')
import c3_baseline as C
from c3_fill import fill_causal, fill_interp, read_mot, write_mot

D = '/content/real_drive/MyDrive/rtdetr_models/c3_baseline'
# 0.7/0.7 최종(재연결+외형 되돌리기까지) = newtr70_m70_fin, 재연결까지 = _rl, BoT-SORT만 = _raw
SRC = globals().get('SRC_DIR') or f'{D}/sweep_botsort_eval35/newtr70_m70_fin/data'
WORK = '/content/c3_fill'                 # 메운 결과를 쓰는 곳 (로컬)

if not glob.glob('/content/sn_gt/**/SNMOT-116', recursive=True):
    with zipfile.ZipFile('/content/real_drive/MyDrive/SoccerNet/tracking/test.zip') as z:
        z.extractall('/content/sn_gt', members=[n for n in z.namelist() if '/img1/' not in n])
SD = {os.path.basename(d): d for d in glob.glob('/content/sn_gt/**/SNMOT-*', recursive=True) if os.path.isdir(d)}
ALL = [f'SNMOT-{n}' for n in range(116, 151)]
HAVE = [s for s in ALL if os.path.exists(f'{SRC}/{s}.txt')]
A = [s for s in HAVE if int(s[6:]) <= 132]
B = [s for s in HAVE if int(s[6:]) > 132]
GT_ROOT = '/content/c3_fill_gt'
SEQ_LEN = C.build_eval_gt([SD[s] for s in HAVE], GT_ROOT)
INFO = {s: C.read_seqinfo(SD[s]) for s in HAVE}
print('SRC', SRC, '\n시퀀스', len(HAVE), '/ 35  | A', len(A), 'B', len(B))
assert len(HAVE) >= 30, 'SRC 경로를 확인하세요 (SNMOT-116.txt 같은 파일이 있어야 함)'


def run(name, seqs, fn, quiet=False):
    """fn(rows, seq) -> rows. WORK/<name>/data/<seq>.txt 로 쓰고 TrackEval"""
    n_add = 0
    for s in seqs:
        rows = read_mot(f'{SRC}/{s}.txt'); out = fn(rows, s) if fn else rows
        n_add += len(out) - len(rows)
        write_mot(f'{WORK}/{name}/data/{s}.txt', out)
    with contextlib.redirect_stdout(io.StringIO()):
        r = C.evaluate_hota({s: SEQ_LEN[s] for s in seqs}, GT_ROOT, WORK, name)
    r['add'] = n_add
    if not quiet:
        show(name, r)
    return r


def show(name, r, base=None):
    d = '' if base is None else f'   (HOTA {r["HOTA"] - base["HOTA"]:+.2f}, DetA {r["DetA"] - base["DetA"]:+.2f}, IDF1 {r["IDF1"] - base["IDF1"]:+.2f})'
    print(f'{name:30s} HOTA {r["HOTA"]:6.2f}  DetA {r["DetA"]:6.2f}  AssA {r["AssA"]:6.2f}  IDF1 {r["IDF1"]:6.2f}  IDSW {r["IDSW"]:5d}  메운 박스 {r["add"]}{d}')


def causal(k, min_age=10, dup=0.3, mx=15):
    return lambda rows, s: fill_causal(rows, n_frames=INFO[s]['seqLength'], k=k, min_age=min_age, dup_iou=dup,
                                       max_extrap=mx, W=INFO[s]['imWidth'], H=INFO[s]['imHeight'])


def interp(k):
    return lambda rows, s: fill_interp(rows, k=k)


CAUSAL = [(f'causal k{k} age{a} dup{d}', causal(k, a, d)) for k in (3, 5, 10, 20) for a in (10,) for d in (0.3,)] + \
         [(f'causal k10 age{a} dup0.3', causal(10, a, 0.3)) for a in (3, 30)] + \
         [(f'causal k10 age10 dup{d}', causal(10, 10, d)) for d in (0.1, 0.5)]
INTERP = [(f'interp k{k}', interp(k)) for k in (5, 10, 20, 30, 60)]


# ===== 셀 2: 교차 선택 (A에서 고르고 B에서 평가, 반대로도) — 10~20분 =====
RES = {}
for pick, held, tag in ((A, B, 'A→B'), (B, A, 'B→A')):
    print(f'\n[{tag}] 고르는 쪽 {len(pick)}개에서 HOTA 최고 설정 찾기')
    bp = run(f'{tag}_pick_base', pick, None, quiet=True); show('  기준(메우기 없음)', bp)
    chosen = {}
    for fam, cands in (('causal', CAUSAL), ('interp', INTERP)):
        best = None
        for name, fn in cands:
            r = run(f'{tag}_pick_{name.replace(" ", "_")}', pick, fn, quiet=True); show('  ' + name, r, bp)
            if best is None or r['HOTA'] > best[0]['HOTA']:
                best = (r, name, fn)
        chosen[fam] = best
    print(f'[{tag}] 평가 쪽 {len(held)}개 (여기 숫자로 다시 고르지 않음)')
    bh = run(f'{tag}_held_base', held, None, quiet=True); show('  기준(메우기 없음)', bh)
    RES[tag] = dict(base=bh)
    for fam, (_, name, fn) in chosen.items():
        r = run(f'{tag}_held_{fam}', held, fn, quiet=True); show(f'  {fam}: {name}', r, bh)
        RES[tag][fam] = (name, r)


# ===== 셀 3: 35개 전체 표 (두 방향이 같은 설정을 골랐을 때 그 설정으로) =====
print('\n[35개 전체]')
b35 = run('ALL_base', HAVE, None, quiet=True); show('기준(메우기 없음)', b35)
for fam, cands in (('causal', CAUSAL), ('interp', INTERP)):
    names = {RES[t][fam][0] for t in RES}
    if len(names) == 1:
        nm = names.pop(); fn = dict(cands)[nm]
        show(f'{fam}: {nm}', run(f'ALL_{fam}', HAVE, fn, quiet=True), b35)
    else:
        print(f'{fam}: 두 방향이 다른 설정을 고름 {sorted(names)} → 35개 전체 숫자 대신 위 교차 결과(평가 쪽)만 보고')
