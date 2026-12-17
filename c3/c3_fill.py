"""
C3 끊긴 트랙 메우기 (2026-11-11, 실험용)

왜: 11/9 BoT-SORT 설정(new_track_thresh 0.7 / match_thresh 0.7)으로 ID는 깔끔해졌지만(HOTA 61.55→64.83)
    프레임당 선수가 0.6명 줄었다. 검출이 잠깐 끊긴 선수의 박스를 메우면 DetA를 되찾을 수 있다.
    검출 박스·ID는 그대로 두고, 빈 프레임에 박스만 더한다. 재연결(c3_relink)·외형 되돌리기(c3_reid) 다음에 붙인다.

두 가지
  fill_causal : 실시간. 트랙이 끊기면 최근 속도로 최대 k프레임까지 박스를 예측해 내보낸다 (지금 프레임까지 정보만 씀).
                돌아오지 않는 트랙(화면 밖으로 나간 선수 등)이면 그 k프레임은 허위경보가 된다 → k를 TUNE에서 고른다.
                - min_age 프레임 이상 보인 트랙만 (짧은 허위 트랙을 늘리지 않게)
                - 예측 박스가 이번 프레임의 실제 검출 박스와 dup_iou 이상 겹치면 내보내지 않음
                  (보통 같은 선수가 새 번호로 잡혔거나 앞을 가린 선수 → 박스가 둘이 되면 허위경보)
                - 박스 중심이 화면 밖이면 그 트랙은 더 메우지 않음
  fill_interp : 오프라인(또는 k프레임 늦게 내보내는 경우). 같은 ID가 k프레임 안에 돌아온 빈 구간만 선형 보간.
                '지연 k프레임 허용 시 상한' 으로 보고용.

결과 (2026-11-11, c3_eval_fill.py, newtr70_m70_fin = 0.7/0.7 최종, 평가용 35개를 반으로 나눠 교차 선택)
  기준 HOTA 64.83 / DetA 73.95 / IDF1 75.81 (11/9 기록과 정확히 같음)
  실시간 fill_causal: 고른 설정(k3) 64.78 / 73.89 / 75.71 → 모든 설정에서 조금씩 나빠짐 (메운 박스 대부분이 허위경보)
  지연 허용 fill_interp: 고른 설정(k10, 두 방향 같음) 64.95 / 74.11 / 75.85, IDSW 1274→1135 → +0.1 수준, 사실상 효과 없음
  결론: 0.7/0.7에서 줄어든 선수(프레임당 -0.6명)는 '이미 있는 트랙이 잠깐 끊긴 것'이 아니라 '트랙이 아예 안 생긴 것'으로 보인다.
        → 파이프라인에는 넣지 않음. 다음 후보는 conf 0.25~0.7 검출이 몇 프레임 이어지면 늦게라도 트랙을 만드는 방식.

입력/출력: rows = array [frame, id, x, y, w, h, conf, ...] (MOT xywh). 메운 행의 conf = fill_conf(기본 0).
"""
import numpy as np


def _iou1(b, B):
    """b (4,), B (N,4) xywh -> (N,) IoU"""
    if len(B) == 0:
        return np.zeros(0)
    ix = np.clip(np.minimum(b[0] + b[2], B[:, 0] + B[:, 2]) - np.maximum(b[0], B[:, 0]), 0, None)
    iy = np.clip(np.minimum(b[1] + b[3], B[:, 1] + B[:, 3]) - np.maximum(b[1], B[:, 1]), 0, None)
    i = ix * iy
    return i / np.maximum(b[2] * b[3] + B[:, 2] * B[:, 3] - i, 1e-9)


class FillStream:
    """한 프레임씩: step(f, items) -> 메운 박스 [(id, x, y, w, h), ...]. items = [(id, x, y, w, h), ...] (이번 프레임 실제 출력)"""

    def __init__(self, k=10, min_age=10, vel_win=5, max_extrap=15, dup_iou=0.3, W=1920, H=1080, keep_size=True):
        self.k, self.min_age, self.vw, self.mx, self.dup = k, min_age, vel_win, max_extrap, dup_iou
        self.W, self.H, self.keep_size = W, H, keep_size
        self.trk = {}            # id -> dict(last_f, hist=[(f, cx, cy, w, h)], age, dead)

    def step(self, f, items):
        live = np.array([it[1:5] for it in items], float).reshape(-1, 4)
        for it in items:
            tid = int(it[0]); x, y, w, h = it[1:5]
            t = self.trk.setdefault(tid, dict(last_f=f, hist=[], age=0, dead=False))
            t['last_f'] = f; t['age'] += 1; t['dead'] = False
            t['hist'].append((f, x + w / 2, y + h / 2, w, h))
            if len(t['hist']) > self.vw:
                t['hist'] = t['hist'][-self.vw:]
        out = []
        for tid in list(self.trk):
            t = self.trk[tid]; gap = f - t['last_f']
            if gap <= 0:
                continue
            if gap > self.k:
                del self.trk[tid]; continue
            if t['dead'] or t['age'] < self.min_age:
                continue
            hs = t['hist']
            if len(hs) >= 2 and hs[-1][0] > hs[0][0]:
                df = hs[-1][0] - hs[0][0]
                vx, vy = (hs[-1][1] - hs[0][1]) / df, (hs[-1][2] - hs[0][2]) / df
            else:
                vx = vy = 0.0
            g = min(gap, self.mx)
            cx, cy = hs[-1][1] + vx * g, hs[-1][2] + vy * g
            w, h = hs[-1][3], hs[-1][4]
            if not (0 <= cx <= self.W and 0 <= cy <= self.H):
                t['dead'] = True; continue
            b = np.array([cx - w / 2, cy - h / 2, w, h])
            if len(live) and _iou1(b, live).max() >= self.dup:
                continue
            out.append((tid, b[0], b[1], w, h))
        return out


def fill_causal(rows, n_frames=None, fill_conf=0.0, **kw):
    rows = np.asarray(rows, float)
    if len(rows) == 0:
        return rows.copy()
    by_f = {}
    for r in rows:
        by_f.setdefault(int(r[0]), []).append(r)
    last = int(n_frames or rows[:, 0].max())
    fs = FillStream(**kw); add = []
    ncol = rows.shape[1]
    for f in range(int(rows[:, 0].min()), last + 1):
        items = [(int(r[1]), *r[2:6]) for r in by_f.get(f, [])]
        for tid, x, y, w, h in fs.step(f, items):
            r = np.full(ncol, -1.0); r[:7] = [f, tid, x, y, w, h, fill_conf]; add.append(r)
    out = np.vstack([rows] + ([np.array(add)] if add else []))
    return out[np.lexsort((out[:, 1], out[:, 0]))]


def fill_interp(rows, k=10, fill_conf=0.0):
    rows = np.asarray(rows, float)
    if len(rows) == 0:
        return rows.copy()
    add = []; ncol = rows.shape[1]
    for tid in np.unique(rows[:, 1]):
        R = rows[rows[:, 1] == tid]; R = R[np.argsort(R[:, 0])]
        for a, b in zip(R[:-1], R[1:]):
            g = int(b[0] - a[0])
            if 1 < g <= k:
                for j in range(1, g):
                    t = j / g; r = np.full(ncol, -1.0)
                    r[:7] = [a[0] + j, tid, *(a[2:6] * (1 - t) + b[2:6] * t), fill_conf]; add.append(r)
    out = np.vstack([rows] + ([np.array(add)] if add else []))
    return out[np.lexsort((out[:, 1], out[:, 0]))]


def read_mot(path):
    rows = [[float(v) for v in l.strip().split(',')] for l in open(path) if l.strip()]
    return np.array(rows) if rows else np.zeros((0, 10))


def write_mot(path, rows):
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        for r in rows:
            f.write(f'{int(r[0])},{int(r[1])},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},' + ','.join(f'{v:g}' for v in r[6:]) + '\n')
