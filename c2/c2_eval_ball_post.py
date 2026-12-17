"""
c2_eval_ball_post — C2 공 후처리(gate / 궤적) 평가: 같은 후보 파일로 IoU0.5 적중% / 허위경보% 계산 (Colab용)

- 적중 = GT 공이 정확히 1개인 프레임에서 출력 박스와 GT의 IoU>=0.5
- 허위경보 = GT 공이 없는 프레임 중 공을 출력한 비율
- 후처리 클래스는 c2_ball_gate.BallGateStream / c2_ball_traj.BallTrajStream 과 같은 규칙(모델·영상 없이 후보 JSON만 필요)
- 분할: TUNE = SNMOT-187~200 (값 고르는 14개), EVAL = SNMOT-116~150 중 설계 때 본 6개(118,132,140,141,142,148) 제외 29개
- 2026-11-03 재현 확인: 궤적 N5 14개 50.3/21.3, 29개 61.2/11.8 (이전 Colab 결과와 정확히 일치), 궤적+외삽3 14개 51.9/32.1 일치
  gate 0.6/0.3 29개 61.3/9.3, 0.55/0.25 62.9/14.0, 0.6/0.2 62.2/11.3 (이전 기록과 0.1 이내)
- 필요한 데이터(NDA, 공유 금지): SoccerNet-Tracking test.zip, ball_topk_ovn1536_all.json
"""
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

class TrajHold:          # 궤적 + 놓친 뒤 최대 hold프레임 외삽 (박스 크기는 직전 출력의 w,h = o[3], o[4])
    def __init__(self, hold=3, **kw):
        self.t = Traj(**kw); self.hold = hold; self.pos = None; self.vel = np.zeros(2); self.miss = 0; self.wh = (12, 12)
    def step(self, c):
        o = self.t.step(c)
        if o is not None:
            p = np.array(o[:2], float)
            self.vel = (p - self.pos) if (self.pos is not None and self.miss == 0) else np.zeros(2)
            self.pos = p; self.miss = 0; self.wh = (o[3], o[4]); return o
        if self.pos is not None and self.miss < self.hold:
            self.miss += 1; self.pos = self.pos + self.vel
            return [self.pos[0], self.pos[1], 0.1, self.wh[0], self.wh[1]]
        self.pos = None; self.vel = np.zeros(2); return None

# ---- 평가: 적중 = GT 공이 정확히 1개인 프레임에서 IoU>=0.5, 허위경보 = GT 공이 없는 프레임에서 출력한 비율 ----
def iou(o, g):
    ox1, oy1, ox2, oy2 = o[0] - o[3] / 2, o[1] - o[4] / 2, o[0] + o[3] / 2, o[1] + o[4] / 2
    gx1, gy1, gx2, gy2 = g[0], g[1], g[0] + g[2], g[1] + g[3]
    iw = max(0, min(ox2, gx2) - max(ox1, gx1)); ih = max(0, min(oy2, gy2) - max(oy1, gy1)); i = iw * ih
    u = (ox2 - ox1) * (oy2 - oy1) + g[2] * g[3] - i
    return i / u if u > 0 else 0

def evaluate(make, seqs, t=0.5):
    n = h = neg = fa = 0
    for s in seqs:
        st = make(); gt = GT[s]; last = max(max(cand[s]), max(gt) if gt else 0)
        for f in range(1, last + 1):
            o = st.step(cand[s].get(f, []))
            k = len(gt.get(f, []))
            if k == 1:
                n += 1; h += (o is not None and iou(o, gt[f][0]) >= t)
            elif k == 0:
                neg += 1; fa += (o is not None)
    return 100 * h / max(1, n), 100 * fa / max(1, neg)

rows = [
    ('gate 0.6/0.3',        lambda: Gate(0.6, 0.3),   '14개 50.4/11.0 | 29개 61.4/9.3'),
    ('gate 0.55/0.25',      lambda: Gate(0.55, 0.25), '14개 52.4/24.7 | 29개 62.9/14.0'),
    ('gate 0.6/0.2',        lambda: Gate(0.6, 0.2),   '14개 51.7/11.9 | 29개 62.3/11.4'),
    ('궤적 N5',              lambda: Traj(),           '14개 50.3/21.3 | 29개 61.2/11.8'),
    ('궤적 N5 + 외삽3(크기 고침)', lambda: TrajHold(3),    '14개 51.9/32.1 (이전 기록, 14개만)'),
]
for name, make, ref in rows:
    a = evaluate(make, TUNE); b = evaluate(make, EVAL)
    print(f'{name:22s} 값 고르는 14개 {a[0]:.1f}/{a[1]:.1f} | 평가용 29개 {b[0]:.1f}/{b[1]:.1f}    [기록: {ref}]')
