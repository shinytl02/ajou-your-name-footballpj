"""
C2 공 검출 후처리 (gate)
  입력: 프레임별 후보 [[cx, cy, conf, w, h], ...]  (RT-DETR ball 모델, imgsz 1536 출력)
  규칙: - 이전 위치+속도로 다음 위치를 예측, 반경 G px 안의 후보는 conf >= tau_lo 면 채택 (끊기지 않게)
        - 예측 근처에 없으면 conf >= tau_hi 인 가장 높은 후보를 새로 채택
        - 아무것도 없으면 최대 hold 프레임까지 등속 외삽(conf 0.1로 표시), 그 이상은 None
  운용값(2026-11-03 변경): tau_hi=0.6, tau_lo=0.3, G=80, hold=3  (C4 val에서 고름. 이전: 0.5/0.2 = C2 TUNE 기준, C4 test 73.5%)
  hold_emit (2026-11-11 추가, 파이프라인 기본 hold=6 hold_emit=1): 놓친 뒤 내부 외삽은 hold 프레임까지 이어가되 화면에는 처음 hold_emit 프레임만 내보냄.
        None이면 hold 프레임 전부 내보냄(예전 동작). 정답 없는 프레임의 허위경보를 줄임 (평가용 29개 15px, 같은 허위경보에서 gate 대비 +1.8~2.8%p, 실험 기록: c2_gate2.py)
  성능: CLEAN 29개 시퀀스 IoU>=0.5 적중 63.5% / 허위경보 21.6%  (gate 없이 thr 0.5: 58.7% / 6.6%)
"""
import numpy as np


def gate(C, s, hi=0.5, lo=0.2, G=80, hold=3):
    """C[s][frame] = 후보 리스트. 반환 {frame: [cx, cy, conf, w, h] | None}"""
    out = {}; pos = None; vel = (0, 0); miss = 0
    for f in sorted(C[s]):
        cands = C[s][f]; pick = None
        pred = (pos[0] + vel[0], pos[1] + vel[1]) if pos else None
        if pred:
            near = [c for c in cands if c[2] >= lo and np.hypot(c[0] - pred[0], c[1] - pred[1]) <= G]
            if near:
                pick = max(near, key=lambda c: c[2])
        if pick is None:
            hc = [c for c in cands if c[2] >= hi]
            if hc:
                pick = max(hc, key=lambda c: c[2])
        if pick is not None:
            new = (pick[0], pick[1])
            vel = (new[0] - pos[0], new[1] - pos[1]) if (pos is not None and miss == 0) else (0, 0)
            pos = new; miss = 0; out[f] = list(pick)
        elif pos is not None and miss < hold:
            miss += 1; pos = pred
            w, h = out.get(f - 1) and out[f - 1][3:5] or (12, 12)
            out[f] = [pred[0], pred[1], 0.1, w, h]
        else:
            pos = None; vel = (0, 0); out[f] = None
    return out


class BallGateStream:
    """gate()와 같은 규칙을 프레임 하나씩 처리하는 실시간 버전. step(cands) -> [cx,cy,conf,w,h] | None"""

    def __init__(self, hi=0.6, lo=0.3, G=80, hold=3, hold_emit=None):        # 기본값 0.6/0.3: C4(공 소유자) val에서 고름. 예전 0.5/0.2는 C4 test 73.5%로 낮았음 (실험 기록: C4_궤적_vs_gate 문서)
        self.hi, self.lo, self.G, self.hold, self.hold_emit = hi, lo, G, hold, hold_emit
        self.pos = None; self.vel = (0, 0); self.miss = 0; self.prev = None

    def step(self, cands):
        pos, vel = self.pos, self.vel
        pick = None
        pred = (pos[0] + vel[0], pos[1] + vel[1]) if pos else None
        if pred:
            near = [c for c in cands if c[2] >= self.lo and np.hypot(c[0] - pred[0], c[1] - pred[1]) <= self.G]
            if near:
                pick = max(near, key=lambda c: c[2])
        if pick is None:
            hc = [c for c in cands if c[2] >= self.hi]
            if hc:
                pick = max(hc, key=lambda c: c[2])
        if pick is not None:
            new = (pick[0], pick[1])
            self.vel = (new[0] - pos[0], new[1] - pos[1]) if (pos is not None and self.miss == 0) else (0, 0)
            self.pos = new; self.miss = 0; out = list(pick)
        elif pos is not None and self.miss < self.hold:
            self.miss += 1; self.pos = pred
            w, h = self.prev and self.prev[3:5] or (12, 12)
            out = [pred[0], pred[1], 0.1, w, h]
            self.prev = out
            if self.hold_emit is not None and self.miss > self.hold_emit:
                return None                      # 내부 외삽은 이어가되 화면에는 안 내보냄
            return out
        else:
            self.pos = None; self.vel = (0, 0); out = None
        self.prev = out
        return out


def top1(C, s):
    """gate 없이 프레임별 conf 최고 후보 1개 (비교용)"""
    return {f: (max(c, key=lambda x: x[2]) if c else None) for f, c in C[s].items()}


def _xyxy(c):                     # c = [cx, cy, conf, w, h]
    return (c[0] - c[3] / 2, c[1] - c[4] / 2, c[0] + c[3] / 2, c[1] + c[4] / 2)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def mine_iou(outs, S, gt_by_seq, t=0.5):
    """outs[s][f] = gate 출력, gt_by_seq[s] = {frame: [(x1,y1,x2,y2),...]}.
    반환 (IoU>=t 적중 %, 허위경보 %)  허위경보 = 공 GT가 없는 프레임에 출력한 비율"""
    n = h = neg = fa = 0
    for s in S:
        gt = gt_by_seq[s]
        for f, p in outs[s].items():
            if f in gt:
                n += 1
                if p is not None and max(iou(_xyxy(p), g) for g in gt[f]) >= t:
                    h += 1
            else:
                neg += 1; fa += (p is not None)
    return 100 * h / max(1, n), 100 * fa / max(1, neg)
