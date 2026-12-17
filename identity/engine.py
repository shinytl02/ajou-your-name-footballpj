"""
identity.engine — C5 신원 식별 (판독 필터 → PARSeq → 트랙 투표 → 로스터 제한 → 문턱 확정 → 재확인)

평가(c5_koshkina_zeroshot · c5_parseq_finetune 의 consolidate)와 같은 확정 규칙에 '재확인'을 더해 실시간으로 돌린다.
  · EVERY 프레임마다 화면 속 선수를 읽는다 (PARSeq 는 1명만 읽어도 13ms 고정 비용이라 한꺼번에 읽는 편이 싸다)
  · 판독 확률 > LEG_TH 인 크롭만 PARSeq 로 읽는다. 판독 모델은 축구(GSR 학습 경기)로 다시 학습한 ResNet34,
    문턱 0.3 (문서 48). 하키 가중치(legibility_resnet34_hockey.pth)를 쓸 때는 WHO_LEG_TH=0.5 로 맞춘다
  · 읽은 번호의 확신도 p ≥ 0.2 만 투표, 두 자리 ×0.61 / 한 자리 ×0.39, 로스터(양 팀 전체)에 있는 번호만
  · 한 번호의 누적 점수 > THR(기본 0.6) 이면 그 순간 확정 (인과적 — 미래 프레임을 보지 않는다)
  · 재확인: 확정된 선수도 RECHECK_EVERY 프레임마다 계속 읽는다. 최근 WINDOW 프레임의 표에서
    다른 번호가 THR 을 넘고 지금 번호의 2배를 넘으면 확정을 취소한다 (추적 ID 전환 대응)
    취소된 트랙은 최근 표를 그대로 들고 다시 투표를 이어간다
  · 팀 바뀜 취소: 확정 때의 팀 라벨(team0/team1)과 반대 팀 라벨이 최근 TF_K 프레임의 TF_RHO 이상이면
    확정을 취소하고 표를 비운다 (다른 팀 선수와 번호가 맞바뀐 경우 — 번호가 안 보여도 잡힌다)
    단, 지금까지 본 팀 라벨에서 적은 쪽 팀이 TF_BALANCE 미만이면(팀 구분이 무너진 경기) 쓰지 않는다
    기본값 켬 (2026-11-12, 문서 50): 옛 추적에서는 game 11 에서 정확도 −1.9%p 로 기각했으나(문서 45),
      새 검출기 · 새 추적(ID 전환 −40%) 위에서 확정 문턱 0.6 과 함께 다시 시험해 채택
  · 번호 이어받기(실험, 기본 끔): 같은 번호로 확정됐던 트랙이 최근 INHERIT_T 프레임 안에 사라졌고 지금 화면에
    그 번호로 확정된 선수가 없으면, 새 트랙은 낮은 문턱(THR_INHERIT)만 넘어도 확정한다 (끊긴 트랙의 이름 빨리 되찾기)
    ⚠ 기본값 끔: 개발용 34 시퀀스(game 4·7)에서 이름 정확도 +0.3%p [−0.0, 0.8] 로 효과가 작음 (문서 46). 실험용으로만 남김

측정 (문서 41·42)
  GT 박스(game 4·7, 34 시퀀스): 재확인 없이 THR 1.0 → 트랙 정밀도 98.6% · 트랙 정확도 79.6%
  실제 추적(RT-DETR + BoT-SORT, 8 시퀀스) 모의실험: 지금 규칙 정밀도 70.2% → 재확인(취소) 75.2%, 읽는 크롭 +44%
  실제 추적에서 틀린 이름의 69~72% 는 확정 뒤 트랙이 다른 선수로 넘어가는 ID 전환이었다 (문서 42·44)
  그중 40% 가 겹친 뒤 맞바뀜이고 그 60% 가 다른 팀 선수끼리 → 팀 바뀜 취소를 시험했으나 홀드아웃에서 기각 (문서 45)
  game 11 홀드아웃(규칙 고정): 재확인 끔 26.9% · 84.2% → 재확인 켬 27.9% · 87.1% (정확도 +1.0%p [0.3, 1.7])
  판독 모델 축구 학습(문서 48): 개발용 34 시퀀스 29.1% · 77.9% → 32.1% · 78.3% (정확도 +3.0%p [2.0, 4.1])
    game 11 확인(규칙 고정): 하키 0.5 27.9% · 87.2% → 축구 0.3 32.1% · 87.2% (정확도 +4.2%p [2.8, 5.8], 정밀도 +0.05%p)
  확정 문턱 1.0 → 0.6 + 팀 바뀜 취소 켬(문서 50, 새 검출기 person_ft · 추적 0.7/0.7 · gate hold6/emit1 위 모의실험):
    개발용 34: 38.9% · 82.4% → 40.8% · 83.9% (정확도 +1.9%p [0.2, 3.3] · 정밀도 +1.5%p [0.03, 3.1]), game 7: 43.3% · 87.1% → 44.7% · 89.1%
    game 11 확인(규칙 고정): 39.4% · 91.4% → 42.3% · 92.5% (정확도 +2.9%p [1.5, 4.4] · 정밀도 +1.1%p)
    ⚠ 옛 추적 위에서는 문턱 0.6 이 정밀도를 떨어뜨림 — 추적 품질이 바뀌면 다시 재야 함

팀 이름 문제
  run_pipeline 의 팀 라벨은 'team0'(밝은 유니폼) / 'team1'(어두운) / 'other'(GK·애매) / 'referee' 다.
  로스터는 home/away 라서 둘을 잇는 대응이 필요하다.
    ① 사전값: 로스터 kit.outfield.primary_rgb 의 밝기로 밝은 팀 = team0
    ② 증거: 한쪽 팀에만 있는 번호로 확정된 트랙의 팀 라벨. 두 라벨의 증거를 합쳐 판단한다 (TEAM_MAP='joint', 기본)
       (team0→A + team1→B) 대 (team0→B + team1→A) 가 합 3건 이상이고 2배 초과이거나, 반대 증거가 0 이면 1건으로도 정한다
       예전 규칙(TEAM_MAP='single'): 라벨 하나에서 3건 이상 + 2배 초과일 때만
       채택 (2026-11-12, 문서 50): '팀 모름'(번호는 확정, 양 팀에 같은 번호라 이름 보류)이 정답 선수의 10.3% → 7.1%
         개발용 34: 40.8% · 83.9% → 43.5% · 84.0% (정확도 +2.7%p [1.2, 4.7]), game 7: 44.7% · 89.1% → 49.6% · 88.6%
         game 11 확인(규칙 고정): 42.3% · 92.5% → 43.2% · 92.3% (정확도 +1.0%p [−0.5, 2.7] · 정밀도 −0.25%p)
  번호 투표는 팀과 상관없이 양 팀 로스터 전체에서 받는다 (팀 라벨이 무너진 경기에서 맞는 표를 버리지 않게).
  팀은 이름을 붙일 때만 쓰고, 양 팀에 다 있는 번호인데 팀을 모르면 이름 대신 'uncertain' 으로 둔다.
"""
from __future__ import annotations
import json
import os
import time
from collections import Counter, defaultdict, deque

import cv2
import numpy as np

LEG_TH, CONF_TH, BIAS2, BIAS1 = 0.3, 0.2, 0.61, 0.39       # LEG_TH 0.3 = 축구 학습 판독 모델 기준 (하키 가중치면 0.5)
STATS = Counter()       # 읽기 비용 집계 (재생 실험용): frames, read_frames(PARSeq 를 부른 프레임), read_crops, leg_crops
_OPP = {'team0': 'team1', 'team1': 'team0'}


# ───────────────────────────────────────────────────────────── 로스터 (문서 01 의 스키마)
class Roster:
    def __init__(self, data=None):
        self.teams = {}            # team_id -> {jersey: display_name}
        self.bright = {}           # team_id -> 유니폼 밝기 (있으면)
        for t in (data or {}).get('teams', []):
            tid = t['team_id']
            self.teams[tid] = {int(p['jersey']): p.get('display_name') or p.get('full_name') or f"#{p['jersey']}"
                               for p in t.get('players', []) if p.get('jersey') is not None}
            rgb = (((t.get('kit') or {}).get('outfield') or {}).get('primary_rgb'))
            if rgb:
                r, g, b = rgb
                self.bright[tid] = 0.2126 * r + 0.7152 * g + 0.0722 * b

    @classmethod
    def load(cls, path):
        if not path:
            return cls()
        with open(path, encoding='utf-8') as f:
            return cls(json.load(f))

    def __bool__(self):
        return bool(self.teams)

    def all_numbers(self):
        return set().union(*self.teams.values()) if self.teams else set(range(1, 100))

    def teams_with(self, n):
        return [t for t, js in self.teams.items() if n in js]


# ───────────────────────────────────────────────────────────── 트랙 상태
class _Track:
    __slots__ = ('W', 'votes', 'number', 'anchor_frame', 'labels', 'last_seen', 'recent', 'revoked', 'team', 'tl', 'app', 'app_n', 'inherited')

    def __init__(self):
        self.W = defaultdict(float); self.votes = 0
        self.number = None; self.anchor_frame = None
        self.labels = Counter(); self.last_seen = -1
        self.recent = deque()      # (frame, 번호, 가중치) — 재확인 창
        self.revoked = 0           # 확정 취소 횟수
        self.team = None           # 확정 때의 팀 라벨 (team0/team1)
        self.tl = deque()          # 최근 팀 라벨 (팀 바뀜 검사용)
        self.app = None; self.app_n = 0   # 이 트랙의 외형 평균 (외형 갤러리용)
        self.inherited = False     # 번호를 읽어서가 아니라 외형 갤러리에서 이어받았나


class Identifier:
    def __init__(self, models, roster=None, thr=0.6, every=5, forget_after=750,
                 recheck=True, recheck_every=10, window=100, restrict=False,
                 teamflip=True, tf_k=25, tf_rho=0.8, tf_balance=0.3, tf_min_labels=500,
                 inherit=False, inherit_t=125, thr_inherit=0.3, leg_th=None, team_map='joint',
                 gallery=False, gal_tau=0.7, gal_margin=0.05, gal_min_obs=3, gal_alpha=0.9,
                 exclusive=True, bias1=None, conf_th=None):
        self.m, self.roster = models, roster or Roster()
        self.leg_th = float(LEG_TH if leg_th is None else leg_th)
        self.thr, self.every, self.forget_after = float(thr), int(every), int(forget_after)
        self.recheck, self.recheck_every, self.window = bool(recheck), int(recheck_every), int(window)
        assert team_map in ('joint', 'single'), team_map
        self.team_map = team_map                   # 'joint' = 두 라벨 증거 합산(기본), 'single' = 예전 규칙
        self.restrict = bool(restrict)             # True: 팀 대응이 정해지면 그 팀 번호만 받음 (예전 규칙)
        self.teamflip, self.tf_k, self.tf_rho = bool(teamflip), int(tf_k), float(tf_rho)
        self.tf_balance, self.tf_min_labels = float(tf_balance), int(tf_min_labels)
        self.team_counts = Counter()               # 지금까지 본 team0/team1 라벨 수 (팀 구분이 살아 있는지 판단)
        self.n_teamflip = 0
        self.inherit, self.inherit_t, self.thr_inherit = bool(inherit), int(inherit_t), float(thr_inherit)
        self.n_inherit = 0
        # 외형 갤러리 (2026-11-14, 실험): 번호를 읽어 확정된 선수의 외형을 (번호, 팀 라벨)마다 기억해 두고,
        # 아직 확정 전인 새 트랙의 외형이 그중 하나와 충분히 닮았으면(코사인 ≥ gal_tau, 2등과 gal_margin 이상 차이)
        # 번호를 다시 읽기 전에 이어받는다. 그 번호의 선수가 지금 화면에 확정돼 있으면 후보에서 뺀다.
        # 이어받은 번호도 재확인(recheck)·팀 바뀜 취소를 그대로 받으므로 다른 번호가 읽히면 취소된다.
        # appearance = {track_id: 외형 벡터} 를 __call__ 에 줘야 동작 (run_pipeline --reid-track 이 추적기 벡터를 넘김)
        # 결과 (2026-11-14, c5_eval_gallery.py, SoccerNet 가중치 thr 0.6 · leg 0.5, 새 C3 추적 위 재생) → 기각, 기본값 끔
        #   TUNE 14: 42.2 · 86.3 → tau 0.8 44.2 · 85.4 (정확도 +2.1 [0.8, 3.6], 정밀도 −1.0)  (tau 0.6 은 정밀도 −13.3, 0.7 은 −4.2)
        #   평가용 29 (tau 0.8, 한 번만): 49.2 · 90.5 → 48.0 · 84.5 (정확도 −1.3 [−3.2, 0.2], 정밀도 −6.0 [−10.4, −2.7])
        #   3초 지연 표시에서도 −2.1. 원인 추정: 같은 팀은 유니폼이 같아 다른 선수와 닮고, 다시 나타날 때까지 간격이 길다
        #   (이름을 잃은 선수의 마지막 확정 뒤 중앙값 208프레임, c5_gap_analysis). 되찾을 수 있는 몫 자체도 4.4%p 로 작다.
        self.gallery, self.gal_tau, self.gal_margin = bool(gallery), float(gal_tau), float(gal_margin)
        self.gal_min_obs, self.gal_alpha = int(gal_min_obs), float(gal_alpha)
        self.gal = {}                              # (번호, 팀 라벨) -> 외형 평균 (L2 정규화)
        self.n_gallery = 0
        # 읽기 실험 (2026-11-14): every = 확정 전 선수를 읽는 간격, recheck_every = 확정된 선수 재확인 간격 (예전엔 둘이 묶여 every=3 이면 재확인이 30프레임마다였음)
        # exclusive: 지금 화면에 같은 번호·같은 팀 라벨로 확정된 다른 트랙이 있으면 새로 확정하지 않음 (같은 팀에 같은 번호는 한 명)
        # bias1 / conf_th: 한 자리 번호 표 가중치(기본 0.39 → 두 번 읽혀야 확정) / 표로 받는 최소 확신도(기본 0.2)
        # 결과 (11/14, c5_eval_more.py, SoccerNet 가중치 thr 0.6 · leg 0.5, 새 C3 추적 위 재생) → every 5 + exclusive 를 기본값으로 (예전 기본: every 10, exclusive 끔)
        #   TUNE 14:   42.2 · 86.3 → e5_x 44.5 · 91.4 (정확도 +2.3 [0.3, 4.5], 정밀도 +5.0 [1.0, 8.5]); x 만 41.6 · 91.8; 정확도만 보고 고른 e3_t0.8_x 는 평가용에서 +1.7 [−0.5, 3.8] · −1.2 로 유의하지 않았음
        #   평가용 29 (2차 확인, 기준을 결과 보기 전에 정함): 49.2 · 90.5 → 51.6 · 90.4 (정확도 +2.3 [1.3, 3.5], 정밀도 −0.1 [−1.3, 1.1])
        #   비용: PARSeq 를 부르는 프레임 7.8% → 11.3%, 프레임당 크롭 0.30 → 0.35
        self.exclusive = bool(exclusive)
        self.bias1 = float(BIAS1 if bias1 is None else bias1); self.conf_th = float(CONF_TH if conf_th is None else conf_th)
        self._live = []
        self.n_blocked = 0
        self.tracks = {}
        self.evidence = Counter()                  # (런타임 라벨, 로스터 팀) -> 확정 건수
        self.timing = []                           # 읽은 프레임의 처리 시간(ms)
        self.n_revoked = 0

    # ── 팀 대응
    def mapping(self):
        """{'team0': team_id, 'team1': team_id} 또는 {} (모름)"""
        teams = list(self.roster.teams)
        if len(teams) != 2:
            return {}
        a, b = teams
        if self.team_map == 'joint':               # 두 라벨의 증거를 합쳐 판단
            e = self.evidence
            s1 = e[('team0', a)] + e[('team1', b)]     # team0 → a, team1 → b
            s2 = e[('team0', b)] + e[('team1', a)]     # team0 → b, team1 → a
            hi, lo = max(s1, s2), min(s1, s2)
            if (hi + lo >= 3 and hi > 2 * lo) or (hi >= 1 and lo == 0):
                return {'team0': a, 'team1': b} if s1 > s2 else {'team0': b, 'team1': a}
        else:
            for lab in ('team0', 'team1'):         # 예전 규칙: 라벨 하나에서 증거가 충분하면 따른다
                ea, eb = self.evidence[(lab, a)], self.evidence[(lab, b)]
                if ea + eb >= 3 and max(ea, eb) > 2 * min(ea, eb):
                    win = a if ea > eb else b
                    return {lab: win, ('team1' if lab == 'team0' else 'team0'): (b if win == a else a)}
        if a in self.roster.bright and b in self.roster.bright:   # 사전값: 밝은 팀 = team0
            hi, lo = (a, b) if self.roster.bright[a] >= self.roster.bright[b] else (b, a)
            return {'team0': hi, 'team1': lo}
        return {}

    def _allowed(self, label, mp):
        if not self.roster:
            return set(range(1, 100))
        if self.restrict and label in mp:
            return set(self.roster.teams[mp[label]])
        return self.roster.all_numbers()           # 기본: 양 팀 번호 전부

    def _resolve(self, st, mp):
        """확정 번호 → (이름, 상태). 양 팀에 다 있는 번호인데 팀을 모르면 이름을 보류한다"""
        n = st.number
        if not self.roster:
            return f'#{n}', 'confirmed'
        label = st.labels.most_common(1)[0][0] if st.labels else None
        if label in mp and n in self.roster.teams[mp[label]]:
            return self.roster.teams[mp[label]][n], 'confirmed'
        owners = self.roster.teams_with(n)
        if len(owners) == 1:
            return self.roster.teams[owners[0]][n], 'confirmed'
        return None, 'uncertain'

    # ── 크롭 (평가 때와 같은 규칙: 높이 < 20 또는 너비 < 5 는 버림, INTER_AREA 128², RGB)
    @staticmethod
    def _crop(img, bbox):
        H, W = img.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
        x2, y2 = min(W, int(round(x2))), min(H, int(round(y2)))
        if y2 - y1 < 20 or x2 - x1 < 5:
            return None
        return cv2.resize(img[y1:y2, x1:x2], (128, 128), interpolation=cv2.INTER_AREA)[:, :, ::-1]

    def _due(self, st, frame_num, team_color):
        if team_color == 'referee':
            return False
        if st.number is None:
            return frame_num % self.every == 0
        return self.recheck and frame_num % self.recheck_every == 0

    def _teams_ok(self):
        """팀 구분이 살아 있나: 본 라벨이 충분하고 적은 쪽 팀이 tf_balance 이상"""
        n = self.team_counts['team0'] + self.team_counts['team1']
        return n >= self.tf_min_labels and min(self.team_counts['team0'], self.team_counts['team1']) >= self.tf_balance * n

    def _tl_major(self, st):
        c = Counter(l for l in st.tl if l in _OPP)
        return c.most_common(1)[0][0] if c else None

    def _inherit_ok(self, st, v, frame_num):
        """번호 이어받기 조건: v 로 확정됐던 트랙이 최근 inherit_t 프레임 안에 화면에서 사라졌고,
        지금 화면에 v 로 확정된 다른 선수가 없으며, 두 트랙의 팀 라벨이 반대가 아님"""
        lab = st.labels.most_common(1)[0][0] if st.labels else None
        hit = False
        for ot in self.tracks.values():
            if ot is st or ot.number != v:
                continue
            if ot.last_seen == frame_num:
                return False
            if frame_num - ot.last_seen <= self.inherit_t:
                olab = ot.labels.most_common(1)[0][0] if ot.labels else None
                if lab in _OPP and olab in _OPP and lab != olab:
                    continue
                hit = True
        return hit

    def _vote(self, st, v, w, frame_num, lab_now):
        """한 표 반영. 확정 전이면 누적, 확정 후면 재확인 창으로 판단"""
        st.recent.append((frame_num, v, w))
        if st.number is None:
            st.W[v] += w; st.votes += 1
            best = max(st.W, key=st.W.get)
            thr = self.thr
            if self.inherit and st.W[best] <= self.thr and st.W[best] > self.thr_inherit and self._inherit_ok(st, best, frame_num):
                thr = self.thr_inherit
                self.n_inherit += 1
            if st.W[best] > thr and self.exclusive and self._taken(st, best):
                self.n_blocked += 1                 # 같은 팀에 같은 번호로 이미 확정된 선수가 화면에 있음 → 표는 쌓아 두고 확정은 보류
                return
            if st.W[best] > thr:
                st.number, st.anchor_frame, st.inherited = best, frame_num, False
                st.team = self._tl_major(st) if self.teamflip else None
                owners = self.roster.teams_with(best) if self.roster else []
                if len(owners) == 1 and lab_now in ('team0', 'team1'):
                    self.evidence[(lab_now, owners[0])] += 1
            return
        while st.recent and frame_num - st.recent[0][0] > self.window:
            st.recent.popleft()
        sc = defaultdict(float)
        for _, vv, ww in st.recent:
            sc[vv] += ww
        m = max(sc, key=sc.get)
        if m != st.number and sc[m] > self.thr and sc[m] > 2 * sc.get(st.number, 0.):
            st.number = st.anchor_frame = st.team = None; st.inherited = False    # 확정 취소 → 최근 표로 다시 시작
            st.W = defaultdict(float, sc)
            st.revoked += 1; self.n_revoked += 1

    def _taken(self, st, n):
        """지금 화면에 n 번으로 확정된 다른 트랙이 있고 팀 라벨이 같거나 모르면 True"""
        lab = st.labels.most_common(1)[0][0] if st.labels else None
        for o in self._live:
            if o is st or o.number != n:
                continue
            olab = o.labels.most_common(1)[0][0] if o.labels else None
            if lab not in _OPP or olab not in _OPP or lab == olab:
                return True
        return False

    # ── 외형 갤러리
    @staticmethod
    def _unit(v):
        v = np.asarray(v, np.float32).reshape(-1)
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else None

    def _gallery_step(self, frame_num, tracks, appearance):
        a = self.gal_alpha
        live, pend = set(), []
        for t in tracks:                               # 지금 화면에 확정돼 있는 번호 (외형 벡터가 이번 프레임에 없어도)
            st = self.tracks[t['track_id']]
            if st.number is not None:
                lab = st.labels.most_common(1)[0][0] if st.labels else None
                live.add((st.number, lab if lab in _OPP else None))
        for t in tracks:
            e = appearance.get(t['track_id'])
            if e is None:
                continue
            e = self._unit(e)
            if e is None:
                continue
            st = self.tracks[t['track_id']]
            st.app = e if st.app is None else self._unit(a * st.app + (1 - a) * e); st.app_n += 1
            lab = st.labels.most_common(1)[0][0] if st.labels else None
            lab = lab if lab in _OPP else None
            if st.number is not None:
                key = (st.number, lab)
                if not st.inherited:                   # 번호를 직접 읽어 확정한 트랙만 갤러리를 갱신 (이어받은 트랙이 틀렸을 때 번지지 않게)
                    g = self.gal.get(key)
                    self.gal[key] = e if g is None else self._unit(a * g + (1 - a) * e)
            elif t.get('team_color') != 'referee' and st.app_n >= self.gal_min_obs:
                pend.append((st, lab))
        if not pend or not self.gal:
            return
        keys = [k for k in self.gal if k not in live]
        if not keys:
            return
        G = np.stack([self.gal[k] for k in keys])
        props = []
        for st, lab in pend:
            sims = G @ st.app
            ok = [i for i, k in enumerate(keys) if not (lab and k[1] and k[1] != lab)]      # 팀 라벨이 반대면 후보에서 뺌
            if not ok:
                continue
            order = sorted(ok, key=lambda i: -sims[i])
            best = order[0]; second = float(sims[order[1]]) if len(order) > 1 else -1.0
            if sims[best] >= self.gal_tau and sims[best] - second >= self.gal_margin:
                props.append((float(sims[best]), st, keys[best]))
        used = set()
        for sim, st, key in sorted(props, key=lambda x: -x[0]):    # 닮은 순서대로, 한 번호는 한 트랙에만
            if key in used:
                continue
            used.add(key)
            st.number, st.anchor_frame, st.inherited = key[0], frame_num, True
            st.team = key[1] if self.teamflip else None
            self.n_gallery += 1

    # ── 한 프레임
    def __call__(self, frame_num, tracks, img, appearance=None):
        mp = self.mapping()
        for t in tracks:
            st = self.tracks.setdefault(t['track_id'], _Track())
            st.last_seen = frame_num
            lab = t.get('team_color')
            if lab:
                st.labels[lab] += 1
            if self.teamflip:
                if lab in _OPP:
                    self.team_counts[lab] += 1
                st.tl.append(lab)
                while len(st.tl) > self.tf_k:
                    st.tl.popleft()
                if st.number is not None and st.team in _OPP and (self.tf_balance <= 0 or self._teams_ok()):
                    vals = [l for l in st.tl if l in _OPP]
                    if len(vals) >= self.tf_k // 2 and sum(l == _OPP[st.team] for l in vals) >= self.tf_rho * len(vals):
                        st.number = st.anchor_frame = st.team = None; st.inherited = False     # 다른 팀 선수로 넘어감 → 확정 취소, 표 비움
                        st.W = defaultdict(float); st.recent = deque()
                        st.revoked += 1; self.n_revoked += 1; self.n_teamflip += 1

        self._live = [self.tracks[t['track_id']] for t in tracks]
        STATS['frames'] += 1
        if frame_num % self.every == 0 or (self.recheck and frame_num % self.recheck_every == 0):
            t0 = time.perf_counter()
            due, crops = [], []
            for t in tracks:
                if not self._due(self.tracks[t['track_id']], frame_num, t.get('team_color')):
                    continue
                c = self._crop(img, t['bbox'])
                if c is not None:
                    due.append(t); crops.append(c)
            if crops:
                crops = np.stack(crops)
                L = self.m.legibility(crops)
                keep = np.where(L > self.leg_th)[0]
                STATS['leg_crops'] += len(crops); STATS['read_crops'] += len(keep); STATS['read_frames'] += int(len(keep) > 0)
                labs, confs = self.m.read(crops[keep]) if len(keep) else ([], [])
                for k, lab, p in zip(keep, labs, confs):
                    t = due[k]; st = self.tracks[t['track_id']]
                    if not lab.isdigit():
                        continue
                    v = int(lab)
                    if not (1 <= v <= 99) or p < self.conf_th or v not in self._allowed(t.get('team_color'), mp):
                        continue
                    self._vote(st, v, p * (BIAS2 if v > 9 else self.bias1), frame_num, t.get('team_color'))
                    mp = self.mapping()
            self.timing.append(1000 * (time.perf_counter() - t0))

        if self.gallery and appearance:
            self._gallery_step(frame_num, tracks, appearance)

        if frame_num % 250 == 0:                   # 오래 안 보인 트랙은 잊는다
            for tid in [k for k, s in self.tracks.items() if frame_num - s.last_seen > self.forget_after]:
                del self.tracks[tid]

        out = {}
        for t in tracks:
            st = self.tracks[t['track_id']]
            if st.number is not None:
                name, status = self._resolve(st, mp)
            else:
                name, status = None, ('uncertain' if st.votes else 'pending')
            out[t['track_id']] = dict(player_name=name, identity_status=status, vote_count=st.votes,
                                      jersey=st.number, source=('gallery' if st.inherited else 'read') if st.number is not None else None)
        return out


# ───────────────────────────────────────────────────────────── run_pipeline 이 부르는 진입점
_ENGINE = None


def configure(models=None, roster=None, thr=None, every=None, recheck=None, teamflip=None, leg_th=None, team_map=None, gallery=None, gal_tau=None):
    """명시적으로 만든다. 안 부르면 첫 identify() 때 환경변수로 만든다."""
    global _ENGINE
    from . import models as M
    _ENGINE = Identifier(models or M.from_env(),
                         roster if isinstance(roster, Roster) else Roster.load(roster or os.environ.get('WHO_ROSTER')),
                         thr=float(thr if thr is not None else os.environ.get('WHO_THR', 0.6)),
                         every=int(every if every is not None else os.environ.get('WHO_EVERY', 5)),
                         recheck=bool(int(recheck if recheck is not None else os.environ.get('WHO_RECHECK', 1))),
                         teamflip=bool(int(teamflip if teamflip is not None else os.environ.get('WHO_TEAMFLIP', 1))),
                         leg_th=float(leg_th if leg_th is not None else os.environ.get('WHO_LEG_TH', LEG_TH)),
                         team_map=team_map or os.environ.get('WHO_TEAM_MAP', 'joint'),
                         gallery=bool(int(gallery if gallery is not None else os.environ.get('WHO_GALLERY', 0))),
                         gal_tau=float(gal_tau if gal_tau is not None else os.environ.get('WHO_GAL_TAU', 0.7)),
                         gal_margin=float(os.environ.get('WHO_GAL_MARGIN', 0.05)),
                         exclusive=bool(int(os.environ.get('WHO_EXCLUSIVE', 1))),
                         bias1=float(os.environ.get('WHO_BIAS1', BIAS1)), conf_th=float(os.environ.get('WHO_CONF_TH', CONF_TH)))
    return _ENGINE


def identify(frame_num, tracks, img, appearance=None):
    """docs/interface.md 계약: tracks=[{track_id, bbox[x1,y1,x2,y2], team_color, confidence}]
    → {track_id: {player_name, identity_status: confirmed|uncertain|pending, vote_count}}
    appearance (선택): {track_id: 외형 벡터}. WHO_GALLERY=1 일 때 외형 갤러리가 씀"""
    global _ENGINE
    if _ENGINE is None:
        configure()
    return _ENGINE(frame_num, tracks, img, appearance)


def reset():
    """장면 전환 등으로 상태를 비울 때"""
    if _ENGINE is not None:
        _ENGINE.tracks.clear()
