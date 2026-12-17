"""공 후처리 방식 B: 궤적 이어붙이기 (교수님 제안, 7주차).

프레임마다 후보 공 여러 개 중에서, 최근 N프레임에 걸쳐 '가장 자연스럽게 이어지는 한 줄 궤적'을 찾아 지금 프레임의 공을 고른다.
- 상태 = '공 없음' 또는 후보 하나.  점수 = (후보 conf - nullc) 합 + 이웃 프레임 후보끼리 가까울수록 보너스.
- 실시간: 지금까지 본 N프레임만 사용(미래 프레임 안 봄). 매 프레임 N프레임 창을 동적계획법(Viterbi)으로 다시 푼다.
- gate(c2_ball_gate.BallGateStream)와 같은 인터페이스: step(cands) -> [cx,cy,conf,w,h] | None
"""
from collections import deque

import numpy as np


class BallTrajStream:
    def __init__(self, N=5, nullc=0.5, rho=0.3, dmax=80.0, K=5):
        self.N, self.nullc, self.rho, self.dmax, self.K = N, nullc, rho, dmax, K
        self.win = deque(maxlen=N)

    def step(self, cands):
        c = sorted(cands or [], key=lambda x: -x[2])[:self.K]
        self.win.append(c)
        # 첫 프레임부터 같은 규칙: 창이 짧으면 있는 만큼만
        prev_score = None; prev_xy = None
        for cs in self.win:
            e = np.concatenate([[0.0], [x[2] - self.nullc for x in cs]])           # 상태 0 = 공 없음
            xy = np.array([[x[0], x[1]] for x in cs], float).reshape(-1, 2)
            if prev_score is None:
                score = e
            else:
                T = np.zeros((len(prev_score), len(e)))                             # 이전 상태 -> 지금 상태 보너스
                if len(prev_xy) and len(xy):
                    d = np.linalg.norm(prev_xy[:, None, :] - xy[None, :, :], axis=2)
                    T[1:, 1:] = self.rho * (1 - 2 * np.minimum(d, self.dmax) / self.dmax)
                score = (prev_score[:, None] + T).max(axis=0) + e
            prev_score, prev_xy = score, xy
        s = int(np.argmax(prev_score))
        return None if s == 0 else list(c[s - 1])


class BallTrajVStream:
    """궤적 + 등속도 항: 연속 세 프레임 후보 a,b,c 에 대해 c 가 b + (b - a) (등속 예측) 근처일수록 보상(rhov).
    rhov=0 이면 BallTrajStream 과 완전히 같다. 상태 = (직전 프레임 상태, 지금 프레임 상태) 쌍 → 2차 동적계획법.
    vmax = 예측 위치와의 거리가 이 값(px) 이상이면 보상 최저(-rhov)."""

    def __init__(self, N=5, nullc=0.5, rho=0.3, rhov=0.4, dmax=80.0, vmax=40.0, K=5):
        self.N, self.nullc, self.rho, self.rhov, self.dmax, self.vmax, self.K = N, nullc, rho, rhov, dmax, vmax, K
        self.win = deque(maxlen=N)

    def _pair(self, xa, xb):                      # 후보 위치 (na,2),(nb,2) -> (na+1, nb+1) 거리 보상 (null 포함 0)
        P = np.zeros((len(xa) + 1, len(xb) + 1))
        if len(xa) and len(xb):
            d = np.linalg.norm(xa[:, None, :] - xb[None, :, :], axis=2)
            P[1:, 1:] = self.rho * (1 - 2 * np.minimum(d, self.dmax) / self.dmax)
        return P

    def step(self, cands):
        c = sorted(cands or [], key=lambda x: -x[2])[:self.K]
        self.win.append(c)
        cs = list(self.win)
        E = [np.concatenate([[0.0], [x[2] - self.nullc for x in f]]) for f in cs]
        XY = [np.array([[x[0], x[1]] for x in f], float).reshape(-1, 2) for f in cs]
        if len(cs) == 1:
            s = int(np.argmax(E[0]))
            return None if s == 0 else list(cs[-1][s - 1])
        S = E[0][:, None] + E[1][None, :] + self._pair(XY[0], XY[1])          # S[i,j]: (t-1 상태 i, t 상태 j)
        for t in range(2, len(cs)):
            ni, nj, nk = len(E[t - 2]), len(E[t - 1]), len(E[t])
            V = np.zeros((ni, nj, nk))
            if ni > 1 and nj > 1 and nk > 1 and self.rhov:
                pred = 2 * XY[t - 1][None, :, :] - XY[t - 2][:, None, :]         # (ni-1, nj-1, 2)
                dev = np.linalg.norm(XY[t][None, None, :, :] - pred[:, :, None, :], axis=3)
                V[1:, 1:, 1:] = self.rhov * (1 - 2 * np.minimum(dev, self.vmax) / self.vmax)
            S = (S[:, :, None] + V).max(axis=0) + E[t][None, :] + self._pair(XY[t - 1], XY[t])
        k = int(np.argmax(S.max(axis=0)))
        return None if k == 0 else list(cs[-1][k - 1])
