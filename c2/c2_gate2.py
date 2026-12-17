"""
C2 공 후처리 gate2 — gate(c2_ball_gate.BallGateStream)를 늘린 버전. 실험용 (2026-11-11)

왜: 11주차 진단에서
  - top5 후보 안에 정답이 있는 비율(오라클) 90.4% vs gate 0.6/0.3 실제 81.6% (15px)
  - gate는 이미 'conf>=0.3 후보만 쓴 오라클'에 거의 닿음 → 남은 틈은 conf 0.3 미만 후보에 있다
  - 실패 원인 1위는 가려짐/안 보임(43%)
  그래서 conf가 낮은 후보를 "맥락(직전 궤적, 선수 위치)"이 받쳐 줄 때만 받아들이는 규칙을 넣어 본다.
  허위경보를 같이 늘리면 의미 없으므로 반드시 '같은 허위경보' 곡선으로 비교한다 (c2_eval_gate2.py).

결과 (2026-11-11, c2_eval_gate2.py, 같은 후보 파일·L2 15px)
  TUNE 14개에서 자동 선택: hold=6, hold_emit=1  (놓친 뒤 6프레임까지 내부에서 위치를 이어 가되 화면에는 첫 1프레임만 출력)
  평가용 29개, 같은 문턱 0.6/0.3:  gate 15px 81.6 / 허위경보 9.3  →  gate2 82.2 / 6.6   (5px 65.7→66.6)
                                   baseline top1 t=0.5 76.8 / 6.5 와 같은 허위경보에서 +5.4%p
  같은 허위경보 곡선(보간): FA 6.5% 79.2→82.1 (+2.8), FA 9.3% 82.4→84.2 (+1.8)
  효과 없음/나빠짐: (A) 약한 후보 받기 -0.1~-1.8, (B) -0.4, (C) 0.0, (D) -0.5~-1.0, (F)는 E와 합치면 오히려 -, (G) -19.9 (신발·양말 오검출로 보임)
  해석: 외삽 출력이 허위경보의 큰 몫이었다. 내부 추적을 길게(hold 3→6) 하면 lo 문턱으로 다시 잡는 경우가 늘어 적중↑,
        화면 출력은 1프레임만 하니 허위경보↓.

모든 옵션의 기본값 = 끔 → BallGateStream 과 출력이 완전히 같다 (test_gate2_equiv 로 확인).

옵션
  (A) lo2, G2, age2 : 2단 문턱. 직전 궤적이 age2 프레임 이상 실제 검출로 이어져 왔으면,
                      예측 위치 G2 px 안의 conf>=lo2 후보도 받아들인다 (lo2 < lo, G2 < G).
  (B) beta          : 속도 지수평균. 0이면 기존(직전 두 프레임 차이). 0.5면 이전 속도와 반반.
  (C) lam           : 예측 근처 후보를 고를 때 conf - lam * (거리/G) 가 가장 큰 것 (0이면 기존: conf 최고).
  (D) confirm       : 새로 잡은 공(예측 근처가 아닌 곳에서 conf>=hi로 시작)을 confirm 프레임 연속 이어져야 출력.
                      출력만 늦추고 내부 추적은 그대로. 1이면 기존. 혼자 튀는 허위경보를 줄이는 용도.
  (E) hold_emit     : 놓친 뒤 외삽(hold) 중 처음 hold_emit 프레임만 출력 (None이면 hold 전부 출력 = 기존).
                      외삽 프레임은 정답이 없는 프레임이면 그대로 허위경보가 되므로 줄여 본다.
  (F) head_pen, head_frac : 선수 박스를 같이 주면(step(cands, players)), 후보가 선수 박스 위쪽
                      head_frac 비율(머리·상체) 안에 있으면 conf에 head_pen을 곱한다 (1.0이면 끔).
                      공 검출기가 머리/흰 양말 등을 공으로 보는 허위경보를 줄이는 용도. 공중볼에는 손해 가능.
  (G) foot_bonus, foot_px : 놓친 동안 예측 위치 foot_px 안에 선수 발(박스 아래 가운데)이 있으면
                      그 선수 발 근처의 conf>=lo2 후보도 받아들인다 (가려졌다 다시 나오는 공). 0이면 끔.
"""
import numpy as np


class BallGate2Stream:
    def __init__(self, hi=0.6, lo=0.3, G=80, hold=3,
                 lo2=None, G2=25, age2=3,
                 beta=0.0, lam=0.0, confirm=1, hold_emit=None,
                 head_pen=1.0, head_frac=0.6, foot_px=0):
        self.hi, self.lo, self.G, self.hold = hi, lo, G, hold
        self.lo2, self.G2, self.age2 = lo2, G2, age2
        self.beta, self.lam, self.confirm, self.hold_emit = beta, lam, confirm, hold_emit
        self.head_pen, self.head_frac, self.foot_px = head_pen, head_frac, foot_px
        self.pos = None; self.vel = (0.0, 0.0); self.miss = 0; self.prev = None
        self.age = 0                 # 실제 검출로 연속 이어진 프레임 수
        self.run = 0                 # 새로 시작한 궤적이 지금까지 이어진 프레임 수 (confirm용)
        self.shown = True            # 지금 궤적을 출력해도 되는지 (confirm 통과)

    # 선수 박스 [(x, y, w, h), ...] 로 후보 conf 조정 (F)
    def _adjust(self, cands, players):
        if self.head_pen >= 1.0 or not players:
            return cands
        out = []
        for c in cands:
            k = c[2]
            for (x, y, w, h) in players:
                if x <= c[0] <= x + w and y <= c[1] <= y + self.head_frac * h:
                    k = k * self.head_pen; break
            out.append([c[0], c[1], k] + list(c[3:]) if k != c[2] else c)
        return out

    def step(self, cands, players=None):
        cands = self._adjust(cands or [], players)
        pos, vel = self.pos, self.vel
        pick = None; near_pick = False
        pred = (pos[0] + vel[0], pos[1] + vel[1]) if pos else None
        if pred:
            near = [c for c in cands if c[2] >= self.lo and np.hypot(c[0] - pred[0], c[1] - pred[1]) <= self.G]
            if near:
                if self.lam:
                    pick = max(near, key=lambda c: c[2] - self.lam * np.hypot(c[0] - pred[0], c[1] - pred[1]) / self.G)
                else:
                    pick = max(near, key=lambda c: c[2])
            # (A) 2단 문턱: 궤적이 충분히 이어져 왔을 때만 가까운 약한 후보도 받기
            if pick is None and self.lo2 is not None and self.age >= self.age2:
                weak = [c for c in cands if c[2] >= self.lo2 and np.hypot(c[0] - pred[0], c[1] - pred[1]) <= self.G2]
                if weak:
                    pick = max(weak, key=lambda c: c[2])
            # (G) 가려진 동안: 예측 근처 선수의 발 근처 약한 후보
            if pick is None and self.foot_px and self.miss > 0 and players and self.lo2 is not None:
                feet = [(x + w / 2, y + h) for (x, y, w, h) in players
                        if np.hypot(x + w / 2 - pred[0], y + h - pred[1]) <= self.foot_px]
                weak = [c for c in cands if c[2] >= self.lo2 and any(np.hypot(c[0] - fx, c[1] - fy) <= self.G2 for fx, fy in feet)]
                if weak:
                    pick = max(weak, key=lambda c: c[2])
            near_pick = pick is not None
        if pick is None:
            hc = [c for c in cands if c[2] >= self.hi]
            if hc:
                pick = max(hc, key=lambda c: c[2])
        if pick is not None:
            new = (pick[0], pick[1])
            if pos is not None and self.miss == 0:
                raw = (new[0] - pos[0], new[1] - pos[1])
                b = self.beta
                self.vel = (b * vel[0] + (1 - b) * raw[0], b * vel[1] + (1 - b) * raw[1]) if b else raw
            else:
                self.vel = (0.0, 0.0)
            if near_pick:
                self.run += 1
            else:                                            # 새로 잡은 공 (예측 근처가 아님) → confirm 다시 셈
                self.run = 1; self.shown = self.confirm <= 1
            if self.run >= self.confirm:
                self.shown = True
            self.age = self.age + 1 if near_pick else 1
            self.pos = new; self.miss = 0
            out = list(pick)
            self.prev = out
            return out if self.shown else None
        elif pos is not None and self.miss < self.hold:
            self.miss += 1; self.pos = pred; self.age = 0
            w, h = self.prev and self.prev[3:5] or (12, 12)
            out = [pred[0], pred[1], 0.1, w, h]
            self.prev = out
            if not self.shown or (self.hold_emit is not None and self.miss > self.hold_emit):
                return None
            return out
        else:
            self.pos = None; self.vel = (0.0, 0.0); self.age = 0; self.run = 0; self.shown = True
            self.prev = None
            return None
