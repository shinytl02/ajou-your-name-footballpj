"""
C3 시퀀스 추적기 — 최근 N프레임을 한꺼번에 보는 윈도우 최소비용흐름(min-cost flow) 추적 (2026-11-15, 실험)

왜: 교수님 피드백(11/9) "C3 도 C2 처럼 시퀀스(궤적) 방식으로 풀어 보라".
    C2 궤적 방식은 공 후보를 최근 N프레임에 걸쳐 가장 자연스럽게 이어지는 경로로 골랐다.
    BoT-SORT 는 프레임마다 바로 짝을 정한다. 여기서는 N프레임 창 안의 검출 전체를 그래프로 놓고,
    모든 선수의 경로를 최소비용흐름으로 한꺼번에 최적화한다 (다중 객체 추적의 고전적인 전역 방법을 창 단위로).

그래프 (프레임 c ~ c+N−1 창)
  출발 S, 도착 T. 검출 d 는 d_in → d_out (용량 1, 비용 = −w_det·(conf − beta): 확신도 높은 검출일수록 쓰는 게 이득)
  기존 트랙 머리 h (마지막으로 확정된 위치, max_age 프레임 안): S → h → d_in (예측 위치와의 거리 + 외형 + 건너뛴 프레임)
  새 트랙: S → d_in (conf ≥ new_thr 일 때만, 비용 c_birth)
  이어짐: d_out → e_in (e 가 1~gap 프레임 뒤, 거리 + 외형 + 건너뛴 프레임), 끝: d_out → T, h → T, 남는 흐름 S → T
  위치는 카메라 움직임(GMC 캐시)을 보정한 좌표에서 비교한다 (카메라가 돌아도 선수 위치가 튀지 않게)
확정: 창의 첫 프레임 c 의 검출만 확정 (어느 경로에 속했는지 = 어느 트랙 번호인지). 다음 프레임에 창을 한 칸 밀어 다시 푼다.
      → 화면 표시가 N−1 프레임 늦다 (N=10 이면 0.36초). 확정된 결과는 다시 바꾸지 않는다.
v1 (beta 0.1, c_birth 2.0, w_app 0.5) 실제 결과 (11/15, c3_eval_trackcache 셀 10, TUNE 14): 8개 설정 모두 망가짐
  추적만 HOTA 45.7~51.3 (BoT-SORT 64.20), 최종 48.2~53.4 (지금 67.70), IDSW 2300~3500 (BoT-SORT 315~403)
  원인 (선수 겹침 · 중복 박스 · 카메라 이동을 넣은 가짜 데이터로 재현): 약한 검출(conf 0.1~0.3, 같은 선수의 중복 · 부분 박스)에도
  점수를 줘서, 최적화가 같은 선수에 '유령 트랙'을 하나 더 만들어 중복 박스를 먹게 함 → 두 트랙이 프레임마다 진짜 박스를 번갈아 가져감.
  새 트랙 비용 2.0 이 검출 하나 점수(약 4)보다 싸서 유령이 쉽게 생김. 창 1프레임(N=1)이면 이 문제가 거의 없음 (가짜 데이터 HOTA 60 → 73)
v2 기본값: beta 0.3 (약한 검출은 이어 주기만, 점수 거의 0), c_birth 5.0 (검출 2개 이상 이어져야 새 트랙), w_app 1.0
  가짜 데이터 (8개 × 300프레임): 추적만 HOTA BoT-SORT 77.31 / v1 60.33 / v2 75.61, 최종 BoT-SORT 79.00 / v2 75.93. v2 의 연결(IDF1 91.9 vs 91.6)은 BoT-SORT 와 비슷하고,
  남은 차이는 박스 위치 (BoT-SORT 는 칼만 필터로 다듬은 박스를 냄) → smooth_tracks 를 둘 다에 붙이면 81.30 vs 80.98
v2 실제 결과 (11/15, c3_eval_trackcache 셀 11) → 기각 (기본 파이프라인은 BoT-SORT 그대로)
  TUNE 14 최종: N5 62.28 (+다듬기 k3 63.18), N10 61.80 (62.69) vs 지금 67.70. 추적만 N5 60.68 vs BoT-SORT 64.20, IDSW 1048 vs 403
  EVAL 35: N5 + 다듬기 k3 65.99 vs 지금 67.84 (−1.85), IDF1 76.72 vs 79.96, IDSW 1602 vs 1009
  v1 보다 TUNE 최종 +10 (53.4 → 63.2) 고쳤지만, 실제 데이터에서는 아직 BoT-SORT 보다 ID 를 약 2.5배 자주 바꾼다
  (BoT-SORT 는 칼만 필터 예측 + IoU + 외형 조건으로 짝을 정함. 여기 위치 비용은 발 위치 거리뿐이라 붙어 있는 선수를 덜 구분함)
  → 이 실험에서 건진 것: smooth_tracks (BoT-SORT 에 붙여 EVAL +0.62)
출력: c3_trackcache.track() 과 같은 rows (frame, id, x, y, w, h, score, 캐시 행 번호) → 같은 post()(재연결 · 외형 되돌리기)·평가를 그대로 쓴다
"""
import math
import numpy as np

EYE3 = np.eye(3, dtype=np.float64)


def _to3(A):
    M = np.eye(3); M[:2] = A; return M


def comp_transforms(cache):
    """카메라 보정 좌표 (1번 프레임 기준). fwd[f]: 보정 → 프레임 f 화면, inv[f]: 화면 → 보정, scl[f]: 화면 크기 → 보정 크기 배율"""
    cum = EYE3.copy(); fwd, inv, scl = {}, {}, {}
    for f in range(1, cache.T + 1):
        cum = _to3(cache.warp[f]) @ cum
        fwd[f] = cum; inv[f] = np.linalg.inv(cum); scl[f] = math.sqrt(abs(np.linalg.det(inv[f][:2, :2])))
    return fwd, inv, scl


def smooth_tracks(rows, cache, k=2, src='det', comp=True):
    """궤적 다듬기 (어느 추적기 결과에나 붙이는 후처리, 화면 표시 k프레임 지연).
    트랙마다 프레임 f 의 박스를 앞뒤 k프레임 안 같은 트랙 박스들로 직선 맞춤한 값으로 바꾼다 (카메라 보정 좌표에서 발 위치 · 키 · 폭).
    속도가 일정하면 늦어지지 않는다. 앞뒤 모두 있고 3개 이상일 때만 바꿈 (트랙 처음 · 끝은 그대로).
    src 'det': 검출 원래 박스로 맞춤, 'row': 추적기가 낸 박스(BoT-SORT 는 칼만 필터 박스)로 맞춤
    결과 (11/15, c3_eval_trackcache 셀 11, 지금 BoT-SORT 최종에 붙임): TUNE 14 k1 +0.35, k2 +0.71, k3 +0.81 (det 가 row 보다 조금 나음)
      EVAL 35 k3 det: HOTA 67.84 → 68.46 (+0.62), DetA 74.53 → 75.18, AssA 61.84 → 62.45, IDF1 79.96 → 80.11, IDSW 1009 → 863
      EVAL 35 k3 row (= run_pipeline --smooth-k 3, 셀 12): HOTA 68.46 (+0.63), IDF1 80.09, IDSW 1009 → 848 → det 와 같음
      대가: 화면 표시 3프레임(0.12초) 지연. k3 가 고른 범위의 끝이라 더 큰 k 는 아직 안 봄
    comp=False (카메라 보정 없이 화면 좌표에서 맞춤): 가짜 데이터에서 다듬기 전 79.00 → 75.3~78.0 으로 오히려 나빠짐 → 보정 필수
    파이프라인: run_pipeline --smooth-k (TrackSmoother, src='row' 와 같은 계산을 실시간으로, 추적기 GMC 를 받아 보정)"""
    fwd, inv, scl = comp_transforms(cache)
    if not comp:                                          # 카메라 보정 없이 화면 좌표에서 맞춤 (파이프라인에서 GMC 를 못 받을 때와 같음)
        fwd = inv = {f: EYE3 for f in fwd}; scl = {f: 1.0 for f in scl}
    by = {}
    for n, r in enumerate(rows):
        by.setdefault(r[1], []).append(n)
    out = list(rows)
    for idx in by.values():
        idx.sort(key=lambda n: rows[n][0])
        P = []
        for n in idx:
            r = rows[n]; f = r[0]
            if src == 'det':
                x1, y1, x2, y2 = (float(v) for v in cache.dets[r[7], 1:5])
            else:
                x1, y1, x2, y2 = r[2], r[3], r[2] + r[4], r[3] + r[5]
            p = inv[f] @ np.array([(x1 + x2) / 2, y2, 1.0])
            P.append((f, p[0], p[1], (y2 - y1) * scl[f], (x2 - x1) * scl[f]))
        P = np.array(P, dtype=np.float64); F = P[:, 0]
        for a, n in enumerate(idx):
            f = F[a]; lo = np.searchsorted(F, f - k); hi = np.searchsorted(F, f + k, side='right'); seg = P[lo:hi]
            if len(seg) < 3 or seg[0, 0] >= f or seg[-1, 0] <= f:
                continue
            X = np.c_[np.ones(len(seg)), seg[:, 0] - f]
            fx, fy, h, w = np.linalg.lstsq(X, seg[:, 1:], rcond=None)[0][0]
            fi = int(f); q = fwd[fi] @ np.array([fx, fy, 1.0]); h, w = h / scl[fi], w / scl[fi]
            r = rows[n]; out[n] = (r[0], r[1], float(q[0] - w / 2), float(q[1] - h), float(w), float(h), *r[6:])
    return out


class SeqTracker:
    def __init__(self, N=10, gap=3, max_age=30, low=0.1, new_thr=0.7, beta=0.3, w_det=6.0, c_birth=5.0,
                 base=0.6, vmax=0.15, w_app=1.0, app_none=0.3, app_conf=0.6, lam_gap=0.02, vel_win=5, mg=15, ema=0.9):
        self.__dict__.update(dict(N=N, gap=gap, max_age=max_age, low=low, new_thr=new_thr, beta=beta, w_det=w_det, c_birth=c_birth,
                                  base=base, vmax=vmax, w_app=w_app, app_none=app_none, app_conf=app_conf, lam_gap=lam_gap,
                                  vel_win=vel_win, mg=mg, ema=ema))

    def run(self, cache):
        from ortools.graph.python import min_cost_flow
        T = cache.T
        # 1) 프레임별 검출, 카메라 보정 좌표 (1번 프레임 기준)
        _, inv, scl = comp_transforms(cache)
        D = {}
        for f in range(1, T + 1):
            idx = cache.rows_of.get(f)
            if idx is None:
                D[f] = []; continue
            out = []
            for g in idx:
                x1, y1, x2, y2, c = cache.dets[g, 1:6]
                if c < self.low:
                    continue
                p = inv[f] @ np.array([(x1 + x2) / 2, y2, 1.0])            # 발 위치
                s = scl[f]
                e = cache.emb[g] if (cache.ok[g] and c >= self.app_conf) else None
                out.append(dict(f=f, g=int(g), x=p[0], y=p[1], h=max((y2 - y1) * s, 1.0), c=float(c), e=e))
            D[f] = out
        tracks = {}                                                          # tid -> dict(hist=[(f,x,y,h)], last, app)
        next_id = 1; rows = []

        def app_cost(a, b):
            if a is None or b is None:
                return self.app_none
            return 1.0 - float(a @ b)

        for c in range(1, T + 1):
            frames = list(range(c, min(c + self.N, T + 1)))
            dets = [d for f in frames for d in D[f]]
            if not D[c]:
                continue
            heads = [(tid, t) for tid, t in tracks.items() if 0 < c - t['last'] <= self.max_age]
            # 노드 번호: S=0, T=1, 머리 2.., 검출 in/out
            nH = len(heads); base_d = 2 + nH
            din = {i: base_d + 2 * i for i in range(len(dets))}; dout = {i: base_d + 2 * i + 1 for i in range(len(dets))}
            st, en, cap, cost = [], [], [], []
            def arc(a, b, w):
                st.append(a); en.append(b); cap.append(1); cost.append(int(round(w * 1000)))
            byf = {}
            for i, d in enumerate(dets):
                byf.setdefault(d['f'], []).append(i)
                arc(din[i], dout[i], -self.w_det * (d['c'] - self.beta))
                arc(dout[i], 1, 0.0)
                if d['c'] >= self.new_thr:
                    arc(0, din[i], self.c_birth)
            for k, (tid, t) in enumerate(heads):
                hn = 2 + k; arc(0, hn, 0.0); arc(hn, 1, 0.0)
                hist = t['hist'][-self.vel_win:]; lf, lx, ly, lh = hist[-1][:4]
                if len(hist) >= 2 and hist[-1][0] > hist[0][0]:
                    df = hist[-1][0] - hist[0][0]; vx, vy = (hist[-1][1] - hist[0][1]) / df, (hist[-1][2] - hist[0][2]) / df
                else:
                    vx = vy = 0.0
                for f in frames:
                    g = f - lf
                    if g < 1 or g > self.max_age:
                        continue
                    gg = min(g, self.mg); px, py = lx + vx * gg, ly + vy * gg; lim = self.base + self.vmax * g
                    for i in byf.get(f, []):
                        d = dets[i]; dist = math.hypot(d['x'] - px, d['y'] - py) / lh
                        if dist <= lim:
                            arc(hn, din[i], dist / lim + self.w_app * app_cost(t['app'], d['e']) + self.lam_gap * (g - 1))
            for i, d in enumerate(dets):
                for f2 in range(d['f'] + 1, min(d['f'] + self.gap, frames[-1]) + 1):
                    lim = self.base + self.vmax * (f2 - d['f'])
                    for j in byf.get(f2, []):
                        e = dets[j]; dist = math.hypot(e['x'] - d['x'], e['y'] - d['y']) / d['h']
                        if dist <= lim:
                            arc(dout[i], din[j], dist / lim + self.w_app * app_cost(d['e'], e['e']) + self.lam_gap * (f2 - d['f'] - 1))
            M = nH + sum(1 for d in dets if d['c'] >= self.new_thr) + 1
            st.append(0); en.append(1); cap.append(M); cost.append(0)                     # 남는 흐름
            mcf = min_cost_flow.SimpleMinCostFlow()
            arcs = mcf.add_arcs_with_capacity_and_unit_cost(np.array(st), np.array(en), np.array(cap), np.array(cost))
            mcf.set_nodes_supplies(np.array([0, 1]), np.array([M, -M]))
            if mcf.solve() != mcf.OPTIMAL:
                continue
            fl = mcf.flows(arcs)
            src = {}                                                         # din 노드 -> 들어온 곳
            for a, (u, v) in enumerate(zip(st, en)):
                if fl[a] > 0 and v >= base_d and (v - base_d) % 2 == 0:
                    src[v] = u
            # 2) 첫 프레임 c 의 검출만 확정
            for i in byf.get(c, []):
                u = src.get(din[i])
                if u is None:
                    continue
                d = dets[i]
                if 2 <= u < base_d:
                    tid = heads[u - 2][0]
                elif u == 0:
                    tid = next_id; next_id += 1
                else:
                    continue                                                 # (첫 프레임 검출은 다른 검출에서 올 수 없음)
                t = tracks.setdefault(tid, dict(hist=[], last=0, app=None))
                t['hist'].append((c, d['x'], d['y'], d['h'])); t['hist'] = t['hist'][-max(self.vel_win, 2):]; t['last'] = c
                if d['e'] is not None:
                    t['app'] = d['e'] if t['app'] is None else (lambda m: m / max(np.linalg.norm(m), 1e-12))(self.ema * t['app'] + (1 - self.ema) * d['e'])
                x1, y1, x2, y2 = cache.dets[d['g'], 1:5]
                rows.append((c, tid, float(x1), float(y1), float(x2 - x1), float(y2 - y1), d['c'], d['g']))
            for tid in [k for k, t in tracks.items() if c - t['last'] > self.max_age]:
                del tracks[tid]
        return rows


def track_seq(cache, **kw):
    """c3_trackcache.track() 과 같은 모양의 rows"""
    return SeqTracker(**kw).run(cache)
