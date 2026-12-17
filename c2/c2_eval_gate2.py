# C2 gate2 평가 — "같은 허위경보"에서 15px 적중률이 오르는지 (Colab, CPU로 충분, GPU 필요 없음)
# 데이터(저장소에 없음, NDA): ball_topk_ovn1536_all.json, SoccerNet test.zip, (선택) 선수 추적 결과 MOT txt 폴더
# 규칙: 값은 값 고르는 14개(TUNE)에서만 고르고, 평가용 29개(EVAL)는 마지막에 한 번만 본다.
# 비교 방식: 문턱(hi, lo=hi-0.3)을 바꿔 가며 (허위경보, 15px 적중) 곡선을 그리고, 허위경보 6.5%(baseline top1 t=0.5)와
#           9.3%(gate 0.6/0.3) 지점에서 적중률을 선형 보간으로 읽는다. → 허위경보를 늘려서 얻은 이득은 빠진다.

# ===== 셀 1: 데이터 (c2_eval_l2_oracle.py 셀 1과 같은 GT/분할) =====
import os, re, json, glob, zipfile, sys
import numpy as np
from google.colab import drive
if not os.path.exists('/content/real_drive/MyDrive'):
    drive.mount('/content/real_drive')
D = '/content/real_drive/MyDrive/rtdetr_models/c3_baseline'
REPO = '/content/wdp'                       # repo 받은 위치 (다르면 고치기)
sys.path.insert(0, REPO + '/c2')
from c2_ball_gate import BallGateStream
from c2_gate2 import BallGate2Stream

# (선택) 선수 박스: C3 추적 결과 폴더(<시퀀스>.txt, MOT 형식). 없으면 None → 옵션 F/G는 건너뜀
PLAYER_DIR = f'{D}/botsort_noreid/data'
if not os.path.isdir(PLAYER_DIR):
    PLAYER_DIR = None

if not glob.glob('/content/sn_gt/**/SNMOT-116', recursive=True):
    with zipfile.ZipFile('/content/real_drive/MyDrive/SoccerNet/tracking/test.zip') as z:
        z.extractall('/content/sn_gt', members=[n for n in z.namelist() if '/img1/' not in n])
SD = {os.path.basename(d): d for d in glob.glob('/content/sn_gt/**/SNMOT-*', recursive=True) if os.path.isdir(d)}

def read_gt_ball(sd):
    info = open(os.path.join(sd, 'gameinfo.ini'), encoding='utf-8', errors='ignore').read()
    ids = {int(m.group(1)) for m in re.finditer(r'trackletID_(\d+)=\s*([^;]+);', info) if m.group(2).strip().lower().startswith('ball')}
    g = {}
    for line in open(os.path.join(sd, 'gt', 'gt.txt')):
        p = line.strip().split(',')
        if len(p) > 5 and int(p[1]) in ids:
            g.setdefault(int(p[0]), []).append((float(p[2]), float(p[3]), float(p[4]), float(p[5])))
    return g

def read_players(s):
    if PLAYER_DIR is None or not os.path.exists(f'{PLAYER_DIR}/{s}.txt'):
        return {}
    P = {}
    for line in open(f'{PLAYER_DIR}/{s}.txt'):
        p = line.strip().split(',')
        if len(p) >= 6:
            P.setdefault(int(float(p[0])), []).append(tuple(float(v) for v in p[2:6]))
    return P

cand = json.load(open(D + '/ball_topk_ovn1536_all.json'))
cand = {s: {int(f): c for f, c in v.items()} for s, v in cand.items()}
GT = {s: read_gt_ball(SD[s]) for s in cand}
PL = {s: read_players(s) for s in cand}
TUNE = [f'SNMOT-{n}' for n in range(187, 201)]
EVAL = [f'SNMOT-{n}' for n in range(116, 151) if n not in (118, 132, 140, 141, 142, 148)]
print('시퀀스', len(cand), '| 선수 박스', '있음' if PLAYER_DIR else '없음(F/G 건너뜀)', '| TUNE', len(TUNE), 'EVAL', len(EVAL))


class Top1:
    def __init__(self, t=0.5): self.t = t
    def step(self, cands, players=None):
        c = max(cands, key=lambda x: x[2]) if cands else None
        return list(c) if c is not None and c[2] >= self.t else None


def evaluate_l2(make, seqs, radii=(5, 10, 15, 20)):
    """c2_eval_l2_oracle.evaluate_l2 와 같은 정의. 적중 = GT 공 1개 프레임에서 중심 거리 <= r, 허위경보 = GT 공 0개 프레임에서 출력"""
    n = neg = fa = 0; h = {r: 0 for r in radii}
    for s in seqs:
        st = make(); gt = GT[s]; pl = PL[s]; last = max(max(cand[s]), max(gt) if gt else 0)
        for f in range(1, last + 1):
            c = cand[s].get(f, [])
            o = st.step(c) if isinstance(st, BallGateStream) else st.step(c, pl.get(f))
            k = len(gt.get(f, []))
            if k == 1:
                n += 1
                if o is not None:
                    g = gt[f][0]; d = float(np.hypot(o[0] - (g[0] + g[2] / 2), o[1] - (g[1] + g[3] / 2)))
                    for r in radii: h[r] += d <= r
            elif k == 0:
                neg += 1; fa += (o is not None)
    return [100 * h[r] / max(1, n) for r in radii] + [100 * fa / max(1, neg)]

# 원래 gate와 옵션 끈 gate2가 같은 숫자인지 먼저 확인 (다르면 아래 결과를 믿지 말 것)
a = evaluate_l2(lambda: BallGateStream(0.6, 0.3), EVAL); b = evaluate_l2(lambda: BallGate2Stream(0.6, 0.3), EVAL)
print('gate 0.6/0.3  원본', [round(v, 1) for v in a], '| gate2(옵션 끔)', [round(v, 1) for v in b], '| 같음' if a == b else '| ★ 다름 ★')
print('기록: gate 0.6/0.3 평가용 29개 15px 81.6 / 허위경보 9.3, baseline top1 0.5 76.8 / 6.5')


# ===== 셀 2: 곡선 + 같은 허위경보 비교 함수 =====
HIS = (0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8)
FA_TARGETS = (6.5, 9.3)

def curve(kw, seqs, his=HIS, r_idx=2):
    """kw: BallGate2Stream 옵션(hi/lo 빼고). 반환 [(허위경보, 15px 적중)] 허위경보 순"""
    pts = []
    for hi in his:
        r = evaluate_l2(lambda: BallGate2Stream(hi=hi, lo=round(hi - 0.3, 2), **kw), seqs)
        pts.append((r[4], r[r_idx]))
    return sorted(pts)

def at_fa(pts, fa):
    x = [p[0] for p in pts]; y = [p[1] for p in pts]
    if fa < x[0] or fa > x[-1]:
        return float('nan')                  # 곡선 범위 밖 (외삽 안 함)
    return float(np.interp(fa, x, y))

def report(name, kw, seqs, base=None):
    pts = curve(kw, seqs); v = [at_fa(pts, t) for t in FA_TARGETS]
    d = '' if base is None else '  (gate 대비 ' + ', '.join(f'{a - b:+.1f}' for a, b in zip(v, base)) + '%p)'
    print(f'{name:38s} ' + '  '.join(f'FA{t}%→{x:5.1f}' for t, x in zip(FA_TARGETS, v)) + d)
    return v


# ===== 셀 3: TUNE 14개에서 옵션 하나씩 켜 보기 =====
print('\n[값 고르는 14개] 같은 허위경보에서 15px 적중률')
base_t = report('gate (옵션 끔)', {}, TUNE)
ABL = [
    ('(A) lo2=0.1 G2=20 age2=3', dict(lo2=0.1, G2=20, age2=3)),
    ('(A) lo2=0.1 G2=30 age2=3', dict(lo2=0.1, G2=30, age2=3)),
    ('(A) lo2=0.15 G2=25 age2=2', dict(lo2=0.15, G2=25, age2=2)),
    ('(A) lo2=0.05 G2=20 age2=5', dict(lo2=0.05, G2=20, age2=5)),
    ('(B) beta=0.5', dict(beta=0.5)),
    ('(B) beta=0.7', dict(beta=0.7)),
    ('(C) lam=0.2', dict(lam=0.2)),
    ('(C) lam=0.5', dict(lam=0.5)),
    ('(D) confirm=2', dict(confirm=2)),
    ('(D) confirm=3', dict(confirm=3)),
    ('(E) hold_emit=0', dict(hold_emit=0)),
    ('(E) hold_emit=1', dict(hold_emit=1)),
    ('(E) hold=6 hold_emit=3', dict(hold=6, hold_emit=3)),
]
if PLAYER_DIR:
    ABL += [
        ('(F) head_pen=0.5 frac=0.6', dict(head_pen=0.5, head_frac=0.6)),
        ('(F) head_pen=0.7 frac=0.4', dict(head_pen=0.7, head_frac=0.4)),
        ('(G) lo2=0.1 foot_px=60 hold=6', dict(lo2=0.1, G2=25, foot_px=60, hold=6)),
    ]
res_t = {name: report(name, kw, TUNE, base_t) for name, kw in ABL}


# ===== 셀 4: TUNE에서 좋았던 것(E hold_emit, F head_pen) 조합 → TUNE 점수로 자동 선택 → EVAL 29개 한 번 =====
# 11/11 셀 3 결과(TUNE): FA 6.5/9.3 둘 다 + 인 것 = (E) hold_emit=1 +3.8/+1.0, (E) hold6/emit3 +1.9/+0.8, (F) 0.7/0.4 +2.5/+0.2
#   (A) 약한 후보 받기 -0.1~-1.8, (B) -0.4, (C) 0.0, (D) -0.5~-1.0, (G) -19.9/-7.5 → 버림
COMBOS = [
    ('E hold_emit=1', dict(hold_emit=1)),
    ('E hold=4 emit=1', dict(hold=4, hold_emit=1)),
    ('E hold=6 emit=1', dict(hold=6, hold_emit=1)),
    ('E hold=6 emit=2', dict(hold=6, hold_emit=2)),
    ('E1 + F 0.7/0.4', dict(hold_emit=1, head_pen=0.7, head_frac=0.4)),
    ('E1 + F 0.6/0.4', dict(hold_emit=1, head_pen=0.6, head_frac=0.4)),
    ('E1 + F 0.7/0.5', dict(hold_emit=1, head_pen=0.7, head_frac=0.5)),
    ('E1 + F 0.8/0.4', dict(hold_emit=1, head_pen=0.8, head_frac=0.4)),
    ('E h6e1 + F 0.7/0.4', dict(hold=6, hold_emit=1, head_pen=0.7, head_frac=0.4)),
]
if not PLAYER_DIR:
    COMBOS = [c for c in COMBOS if 'head_pen' not in c[1]]
print('\n[값 고르는 14개] 조합')
base_t = report('gate (옵션 끔)', {}, TUNE)
scores = []
for name, kw in COMBOS:
    v = report(name, kw, TUNE, base_t)
    ok = all(a > b for a, b in zip(v, base_t))                      # 두 허위경보 지점 모두 gate보다 높아야 후보
    scores.append((np.mean(v) if ok else -1, name, kw))
BEST_SCORE, BEST_NAME, BEST = max(scores, key=lambda x: x[0])
if BEST_SCORE < 0:
    BEST_NAME, BEST = 'gate(옵션 끔) — 두 지점 모두 나은 조합이 없음', {}
if globals().get('PICK'):
    BEST_NAME, BEST = 'PICK(직접 지정)', PICK
print(f'\n→ TUNE으로 고른 설정: {BEST_NAME} {BEST}')

print('\n[평가용 29개]  ← 이 숫자를 보고 설정을 다시 바꾸면 안 됨')
base_e = report('gate (옵션 끔)', {}, EVAL)
report('gate2 ' + BEST_NAME, BEST, EVAL, base_e)
print('  (기록: baseline top1 t=0.5 = 15px 76.8 / 허위경보 6.5, gate 0.6/0.3 = 81.6 / 9.3)')
for hi in (0.5, 0.55, 0.6, 0.65, 0.7):
    r = evaluate_l2(lambda: BallGate2Stream(hi=hi, lo=round(hi - 0.3, 2), **BEST), EVAL)
    print(f'  gate2 hi={hi}/lo={round(hi - 0.3, 2)}: 5/10/15/20px {r[0]:.1f}/{r[1]:.1f}/{r[2]:.1f}/{r[3]:.1f}  허위경보 {r[4]:.1f}')
