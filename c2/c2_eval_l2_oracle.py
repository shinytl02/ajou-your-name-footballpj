# C2 공 위치 평가(중심 L2 거리 px) + 후보 안 정답 존재율(오라클 상한). Colab용(데이터는 저장소에 없음: ball_topk_ovn1536_all.json, SoccerNet test.zip).
# 실행: 아래 셀을 위에서부터 차례로. 결과 기록: 프로젝트 문서 C2_L2거리기준_baseline_gate_궤적_같은허위경보, C2_후보안_정답존재율_오라클상한

# ===== 셀 1: 데이터 + 후처리 클래스 (런타임 새로 시작했으면 먼저 돌려야 함) =====
import os, re, json, glob, zipfile
import numpy as np
from collections import deque
from google.colab import drive
if not os.path.exists('/content/real_drive/MyDrive'):
    drive.mount('/content/real_drive')
D = '/content/real_drive/MyDrive/rtdetr_models/c3_baseline'

# ---- GT 공 (영상 이미지는 빼고 gt/gameinfo만 풀기) ----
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
            g.setdefault(int(p[0]), []).append((float(p[2]), float(p[3]), float(p[4]), float(p[5])))      # x, y, w, h (왼쪽 위 기준)
    return g

cand = json.load(open(D + '/ball_topk_ovn1536_all.json'))
cand = {s: {int(f): c for f, c in v.items()} for s, v in cand.items()}
GT = {s: read_gt_ball(SD[s]) for s in cand}
print('시퀀스', len(cand), '| 예시 키', list(cand)[:2])

TUNE = [f'SNMOT-{n}' for n in range(187, 201)]
EVAL = [f'SNMOT-{n}' for n in range(116, 151) if n not in (118, 132, 140, 141, 142, 148)]
print('값 고르는', len(TUNE), '평가용', len(EVAL))

# ---- 후처리 클래스 (repo 코드와 같은 규칙) ----
class Gate:
    def __init__(self, hi=0.6, lo=0.3, G=80, hold=3):
        self.hi, self.lo, self.G, self.hold = hi, lo, G, hold
        self.pos = None; self.vel = (0, 0); self.miss = 0; self.prev = None
    def step(self, cands):
        pos, vel = self.pos, self.vel; pick = None
        pred = (pos[0] + vel[0], pos[1] + vel[1]) if pos else None
        if pred:
            near = [c for c in cands if c[2] >= self.lo and np.hypot(c[0] - pred[0], c[1] - pred[1]) <= self.G]
            if near: pick = max(near, key=lambda c: c[2])
        if pick is None:
            hc = [c for c in cands if c[2] >= self.hi]
            if hc: pick = max(hc, key=lambda c: c[2])
        if pick is not None:
            new = (pick[0], pick[1])
            self.vel = (new[0] - pos[0], new[1] - pos[1]) if (pos is not None and self.miss == 0) else (0, 0)
            self.pos = new; self.miss = 0; out = list(pick)
        elif pos is not None and self.miss < self.hold:
            self.miss += 1; self.pos = pred
            w, h = self.prev and self.prev[3:5] or (12, 12)
            out = [pred[0], pred[1], 0.1, w, h]
        else:
            self.pos = None; self.vel = (0, 0); out = None
        self.prev = out
        return out

class Traj:
    def __init__(self, N=5, nullc=0.5, rho=0.3, dmax=80.0, K=5):
        self.N, self.nullc, self.rho, self.dmax, self.K = N, nullc, rho, dmax, K
        self.win = deque(maxlen=N)
    def step(self, cands):
        c = sorted(cands or [], key=lambda x: -x[2])[:self.K]
        self.win.append(c)
        prev_score = None; prev_xy = None
        for cs in self.win:
            e = np.concatenate([[0.0], [x[2] - self.nullc for x in cs]])
            xy = np.array([[x[0], x[1]] for x in cs], float).reshape(-1, 2)
            if prev_score is None: score = e
            else:
                T = np.zeros((len(prev_score), len(e)))
                if len(prev_xy) and len(xy):
                    d = np.linalg.norm(prev_xy[:, None, :] - xy[None, :, :], axis=2)
                    T[1:, 1:] = self.rho * (1 - 2 * np.minimum(d, self.dmax) / self.dmax)
                score = (prev_score[:, None] + T).max(axis=0) + e
            prev_score, prev_xy = score, xy
        s = int(np.argmax(prev_score))
        return None if s == 0 else list(c[s - 1])


class Top1:                                   # 후처리 없음: 확신도 1등 후보를 t 이상일 때만 출력 (baseline)
    def __init__(self, t=0.5): self.t = t
    def step(self, cands):
        c = max(cands, key=lambda x: x[2]) if cands else None
        return list(c) if c is not None and c[2] >= self.t else None

# ---- 평가(L2 거리): 적중 = GT 공이 정확히 1개인 프레임에서 출력 중심과 GT 중심의 유클리드(L2) 거리 <= r px
#      허위경보 = GT 공이 없는 프레임에서 공을 출력한 비율
def evaluate_l2(make, seqs, radii=(5, 10, 15, 20)):
    n = neg = fa = 0; h = {r: 0 for r in radii}
    for s in seqs:
        st = make(); gt = GT[s]; last = max(max(cand[s]), max(gt) if gt else 0)
        for f in range(1, last + 1):
            o = st.step(cand[s].get(f, []))
            k = len(gt.get(f, []))
            if k == 1:
                n += 1
                if o is not None:
                    g = gt[f][0]; d = float(np.hypot(o[0] - (g[0] + g[2] / 2), o[1] - (g[1] + g[3] / 2)))
                    for r in radii: h[r] += d <= r
            elif k == 0:
                neg += 1; fa += (o is not None)
    return [100 * h[r] / max(1, n) for r in radii] + [100 * fa / max(1, neg)]

# ===== 결과: 공 위치를 L2 거리(px) 기준으로 비교 (같은 후보 파일, 같은 평가 코드) =====
def show(title, makers, seqs):
    print(f'\n[{title}]  적중률(%) = 중심 L2 거리 <= r px / 허위경보(%)')
    print(f'{"방법":28s} {"5px":>6s} {"10px":>6s} {"15px":>6s} {"20px":>6s} {"허위경보":>8s}')
    for name, mk in makers:
        r = evaluate_l2(mk, seqs); print(f'{name:28s} {r[0]:6.1f} {r[1]:6.1f} {r[2]:6.1f} {r[3]:6.1f} {r[4]:8.1f}')

MAIN = [('baseline top1 conf>=0.5', lambda: Top1(0.5)),
        ('gate 0.5/0.2 (예전 기본)', lambda: Gate(0.5, 0.2)),
        ('gate 0.6/0.3 (현재)', lambda: Gate(0.6, 0.3)),
        ('궤적 nullc 0.5 (기본)', lambda: Traj(nullc=0.5))]
show('평가용 29개', MAIN, EVAL)
show('값 고르는 14개', MAIN, TUNE)

# 같은 허위경보 수준에서 비교하려고 문턱값을 바꿔 본다 (평가용 29개)
SWEEP = ([(f'top1 t={t}', (lambda t=t: Top1(t))) for t in (0.3, 0.4, 0.5, 0.6, 0.7)] +
         [(f'gate hi={h}/lo={round(h - 0.3, 2)}', (lambda h=h: Gate(h, round(h - 0.3, 2)))) for h in (0.5, 0.6, 0.7)] +
         [(f'궤적 nullc={c}', (lambda c=c: Traj(nullc=c))) for c in (0.4, 0.45, 0.5, 0.55, 0.6, 0.65)])
show('문턱 바꿔 보기 (평가용 29개)', SWEEP, EVAL)

# ===== 셀 2: 오라클 상한 (셀 1을 먼저 돌렸어야 함) =====
# 질문: 후보 안에 정답에 가까운 게 "있기는" 한가? (있는데 못 고르면 → 고르는 방식 문제 / 아예 없으면 → 검출기 문제)
# 오라클 = 정답을 아는 척하고 후보 중 정답에 제일 가까운 걸 고른다고 가정한 상한. 실제로 쓸 수 있는 방법은 아님.
def oracle_recall(seqs, radii=(5, 10, 15, 20), K=5, min_conf=0.0):
    n = 0; h = {r: 0 for r in radii}; nocand = 0
    for s in seqs:
        gt = GT[s]
        for f in range(1, max(max(cand[s]), max(gt) if gt else 0) + 1):
            if len(gt.get(f, [])) != 1: continue
            n += 1
            g = gt[f][0]; gx, gy = g[0] + g[2] / 2, g[1] + g[3] / 2
            cs = sorted([c for c in cand[s].get(f, []) if c[2] >= min_conf], key=lambda c: -c[2])[:K]
            if not cs: nocand += 1; continue
            d = min(float(np.hypot(c[0] - gx, c[1] - gy)) for c in cs)
            for r in radii: h[r] += d <= r
    return [100 * h[r] / max(1, n) for r in radii] + [100 * nocand / max(1, n), n]

def show_oracle(title, seqs):
    print(f'\n[{title}]  정답 공이 1개인 프레임 중, 후보 안에 정답과 r px 이내인 게 있는 비율(%)')
    print(f'{"후보 범위":26s} {"5px":>6s} {"10px":>6s} {"15px":>6s} {"20px":>6s} {"후보0개":>8s}')
    for name, K, mc in [('top1 (확신도 1등만)', 1, 0.0), ('top3', 3, 0.0), ('top5 (전부)', 5, 0.0),
                         ('top5 중 conf>=0.1', 5, 0.1), ('top5 중 conf>=0.3', 5, 0.3), ('top5 중 conf>=0.5', 5, 0.5)]:
        r = oracle_recall(seqs, K=K, min_conf=mc)
        print(f'{name:26s} {r[0]:6.1f} {r[1]:6.1f} {r[2]:6.1f} {r[3]:6.1f} {r[4]:8.1f}')
    print(f'(프레임 수 {int(r[5])})')

show_oracle('평가용 29개', EVAL)
show_oracle('값 고르는 14개', TUNE)

# 지금 방법들과 나란히 보기 (평가용 29개, 15px 기준)
print('\n[15px 적중률: 오라클 상한 vs 실제 방법 (평가용 29개)]')
top5 = oracle_recall(EVAL, K=5)[2]; top5c = oracle_recall(EVAL, K=5, min_conf=0.3)[2]
for name, mk in [('top1 t=0.4', lambda: Top1(0.4)), ('gate 0.6/0.3', lambda: Gate(0.6, 0.3)), ('궤적 nullc 0.5', lambda: Traj(nullc=0.5))]:
    r = evaluate_l2(mk, EVAL)
    print(f'{name:16s} 15px {r[2]:5.1f}% (허위경보 {r[4]:4.1f}%) | 오라클 top5 {top5:5.1f}% → 고르기 틈 {top5 - r[2]:4.1f}%p | conf>=0.3만 쓴 오라클 {top5c:5.1f}%')
