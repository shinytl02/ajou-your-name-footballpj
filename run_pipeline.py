"""
통합 실행: 영상 -> 선수 검출+추적(BoT-SORT) -> ID 재연결 -> 팀 구분 -> 공 검출+gate -> 공 소유자 -> JSON + 오버레이 영상
  python run_pipeline.py --video match.mp4 --person-weights person.pt --ball-weights ball.pt --out out/
출력
  out/frames.jsonl   프레임마다 한 줄, docs/interface.md 형식 (+ ball 필드)
  out/overlay.mp4    박스·ID·팀색·공·소유자 표시. 이름은 신원 모듈이 없으면 '?'
신원(C5) 연결 지점: 프로젝트 루트에 identity/ 패키지가 있고 `identify(frame_num, tracks, img) -> {track_id: {...}}`
  를 제공하면 자동으로 불러 쓴다. 반환 값: {'player_name', 'identity_status', 'vote_count'}
"""
import os, sys, json, time, argparse, logging
from collections import defaultdict, deque
HERE = os.path.dirname(os.path.abspath(__file__))
for d in ('c2', 'c3', 'c4', 'c5'):
    sys.path.insert(0, os.path.join(HERE, d))
import numpy as np
import cv2
import c3_baseline as C
from c2_ball_gate import BallGateStream
from c2_ball_traj import BallTrajStream
from c3_relink import Relinker
from c3_reid import ReIDEmbedder, AppearanceSwapper
from c3_team import TeamAssigner, teams_compatible
from c4_baseline import PossessionStream

TEAM_BGR = {'team0': (255, 140, 30), 'team1': (50, 50, 255), 'other': (160, 160, 160), None: (110, 110, 110)}


class PitchFilter:
    """경기장(잔디) 밖에 있는 사람(벤치, 코치, 볼보이, 관중)의 박스를 거른다.
    잔디색 영역(HSV H30-70, S>60)에서 가장 큰 덩어리의 볼록 껍질을 경기장으로 보고, 박스 발 위치가 그 안(+작은 여유)에 있어야 통과.
    카메라가 움직이므로 every프레임마다 다시 계산. 잔디가 화면의 20% 미만이면(클로즈업 등) 거르지 않음."""

    def __init__(self, every=5, margin=0.08, min_frac=0.2, width=320):
        self.every, self.margin, self.min_frac, self.width = every, margin, min_frac, width
        self.n = 0; self.hull = None; self.scale = 1.0; self.frac = 0.0

    def _fit(self, img):
        sc = self.width / img.shape[1]; small = cv2.resize(img, (self.width, max(1, int(img.shape[0] * sc))))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        m = ((hsv[..., 0] >= 30) & (hsv[..., 0] <= 70) & (hsv[..., 1] > 60)).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        self.scale = sc; self.hull = None; self.frac = float(m.mean()) / 255        # 화면 중 잔디 비율 (와이드샷 판단에도 씀)
        if self.frac < self.min_frac:
            return
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cs:
            c = max(cs, key=cv2.contourArea)
            if cv2.contourArea(c) / m.size >= self.min_frac:
                self.hull = cv2.convexHull(c)

    def keep(self, img, rows):
        """rows: [(raw_id, x, y, w, h, conf)] -> 경기장 안에 발이 있는 것만"""
        if self.n % self.every == 0:
            self._fit(img)
        self.n += 1
        if self.hull is None:
            return rows
        out = []
        for r in rows:
            _, x, y, w, h, _c = r
            pt = ((x + w / 2) * self.scale, (y + h) * self.scale)
            if cv2.pointPolygonTest(self.hull, pt, True) >= -self.margin * h * self.scale:
                out.append(r)
        return out


class _FrameEmb:
    """외형 되돌리기(AppearanceSwapper)용: 추적기가 이번 프레임에 이미 뽑은 외형 벡터를 그대로 돌려줌 (다시 계산 안 함, --reid-track)"""

    def __init__(self):
        self.E = np.zeros((0, 512), np.float32); self.ok = np.zeros(0, bool)

    def set(self, embs):
        self.ok = np.array([e is not None for e in embs], bool)
        self.E = np.stack([e if e is not None else np.zeros(512, np.float32) for e in embs]).astype(np.float32) if embs else np.zeros((0, 512), np.float32)

    def embed(self, img, boxes):
        return self.E, self.ok


class TrackSmoother:
    """궤적 다듬기 (C3, 11/15 · c3/c3_seqtrack.smooth_tracks 와 같은 계산을 실시간으로). 화면 · frames.jsonl 이 k프레임 늦게 나간다.
    프레임 t 의 선수 박스(발 위치 · 키 · 폭)를 t−k ~ t+k 같은 번호 박스들로 직선 맞춤한 값으로 바꾼다. 앞뒤 모두 있고 3개 이상일 때만.
    카메라 보정: 추적기 GMC 가 계산한 프레임 간 변환(이전 → 이번 2x3)으로 창 안 박스를 프레임 t 좌표로 옮긴 뒤 맞춘다 (보정이 없으면
    가짜 데이터에서 오히려 나빠졌음). 속도가 일정하면 늦어지지 않는다. 바뀌는 것은 tracks 의 bbox 뿐 (팀 · 공 소유자 · 이름은 원래 박스로 이미 계산됨)
    추적기가 낸 박스로 맞춘다 (= smooth_tracks src='row', 오프라인 함수와 박스 차이 0.05px 이하).
    SoccerNet 평가용 35개 (c3_eval_trackcache 셀 12, k3 row): HOTA 67.84 → 68.46, IDF1 79.96 → 80.09, IDSW 1009 → 848"""

    def __init__(self, k=3):
        self.k = k; self.win = deque(); self.out = deque()      # win: [(번호 → 원래 bbox, 이전 → 이번 3x3)] 최근 2k+1 프레임, out: 아직 안 내보낸 (res, img)

    def push(self, res, img, warp=None):
        """이번 프레임 결과를 넣고, 내보낼 준비가 된 [(res, img)] 를 돌려준다 (처음 k프레임은 빈 목록)"""
        W = np.eye(3)
        if warp is not None:
            W[:2] = warp
        self.win.append(({t['track_id']: t['bbox'] for t in res['tracks']}, W)); self.out.append((res, img))
        if len(self.win) > 2 * self.k + 1:
            self.win.popleft()
        return [self._emit()] if len(self.out) > self.k else []

    def flush(self):
        """영상 끝: 남은 프레임을 있는 만큼의 앞뒤로 다듬어 모두 내보냄"""
        out = []
        while self.out:
            out.append(self._emit())
        return out

    def _emit(self):
        t = len(self.win) - len(self.out); res, img = self.out.popleft()
        n = len(self.win); M = [None] * n; M[t] = np.eye(3)
        A = np.eye(3)
        for j in range(t + 1, n):                               # 프레임 j → t: (t → j 변환)의 역
            A = self.win[j][1] @ A; M[j] = np.linalg.inv(A)
        A = np.eye(3)
        for j in range(t - 1, -1, -1):                          # 프레임 j → t = W_t ⋯ W_{j+1}
            A = A @ self.win[j + 1][1]; M[j] = A
        tracks = []
        for tr in res['tracks']:
            pts = []
            for j in range(max(0, t - self.k), min(n, t + self.k + 1)):     # 영상 끝(flush)에서는 창이 t 기준 가운데가 아님
                b = self.win[j][0].get(tr['track_id'])
                if b is None:
                    continue
                x1, y1, x2, y2 = b; p = M[j] @ np.array([(x1 + x2) / 2, y2, 1.0]); s = abs(np.linalg.det(M[j][:2, :2])) ** 0.5
                pts.append((j - t, p[0], p[1], (y2 - y1) * s, (x2 - x1) * s))
            if len(pts) >= 3 and pts[0][0] < 0 < pts[-1][0]:
                P = np.array(pts); X = np.c_[np.ones(len(P)), P[:, 0]]
                fx, fy, h, w = np.linalg.lstsq(X, P[:, 1:], rcond=None)[0][0]
                tr = dict(tr, bbox=[round(float(fx - w / 2), 1), round(float(fy - h), 1), round(float(fx + w / 2), 1), round(float(fy), 1)])
            tracks.append(tr)
        return dict(res, tracks=tracks), img


def record_gmc(tracker, store):
    """BoT-SORT 가 이번 프레임에 계산한 카메라 움직임(GMC, 이전 → 이번 프레임 2x3)을 store['cur'] 에 남기게 함 (궤적 다듬기용, 한 번만 감쌈)"""
    g = getattr(tracker, 'gmc', None)
    if g is None or getattr(g, '_recorded', False):
        return
    orig = g.apply

    def apply(raw_frame, detections=None):
        H = orig(raw_frame, detections); store['cur'] = np.array(H, dtype=np.float64); return H
    g.apply = apply; g._recorded = True


class Pipeline:
    """모델 호출은 밖에서 하고, 그 뒤 처리(재연결·팀·gate·소유자·출력)만 담당 → 모델 없이도 테스트 가능"""

    ID_STRIDE = 100000          # 컷이 생길 때마다 ID 범위를 옮겨서 컷 전후 ID가 안 겹치게 함

    def __init__(self, warm=150, alpha=0.8, N=0, identify=None, min_players=4, team_kw=None, relink_team=True, pitch_filter=True, reid=None, reid_kw=None, ball_post='gate', ball_kw=None,
                 relink_kw=None, app_tau=None, emb_src=None, c4_ball='internal'):
        self.ball_post = ball_post
        self.c4_ball = c4_ball                  # 'display' = 화면에 표시하는 공으로 소유자 판정 / 'internal' = gate 내부 위치(hold 프레임까지)도 씀
        self.ball_kw = ball_kw if ball_kw is not None else dict(hold=6, hold_emit=1)      # gate2 E: 놓친 뒤 6프레임까지 추적, 화면엔 첫 1프레임만
        self.reid, self.reid_kw = reid, reid_kw or {}
        # --reid-track: 추적기가 이미 뽑은 외형 벡터(emb_src['cur'] = {raw_id: 벡터})를 재연결 외형 조건(app_tau)과 외형 되돌리기에 그대로 씀
        self.relink_kw, self.app_tau, self.emb_src, self.mem = relink_kw or {}, app_tau, emb_src, {}
        self.swap_emb = _FrameEmb() if (emb_src is not None and reid is not None) else reid
        self.swap = AppearanceSwapper(self.swap_emb, **self.reid_kw) if reid is not None else None        # 겹친 뒤 서로 바뀐 번호를 외형으로 되돌림(없으면 안 씀)
        self.relink = Relinker(**self.relink_kw); self.team = TeamAssigner(warm=warm, **(team_kw or {}))
        self.gate = self.new_ball_post(); self.poss = PossessionStream(alpha, N)
        self.identify = identify; self.f = 0; self.idmap = {}
        try:                                                            # identify 가 appearance 를 받는지 (예전 identity 와도 호환)
            import inspect
            self._id_app = identify is not None and 'appearance' in inspect.signature(identify).parameters
        except (TypeError, ValueError):
            self._id_app = False
        self.epoch = 0; self.prev_small = None; self.prev_hist = None
        self.relink_team = relink_team; self.pitch = PitchFilter() if pitch_filter else None; self.min_players = min_players; self.recent = []; self.shot = 'wide'; self.alpha, self.N = alpha, N

    def new_ball_post(self):
        """공 후처리: 'traj'(기본, 최근 N프레임 궤적 이어붙이기) 또는 'gate'(문턱값+거리 제한). 둘 다 step(cands)->공|None"""
        return BallTrajStream() if self.ball_post == 'traj' else BallGateStream(**self.ball_kw)

    def detect_cut(self, img):
        """장면 전환 감지: 작게 줄인 화면의 차이 + 색 히스토그램 상관. 감지하면 상태를 초기화한다(다음 프레임부터 새 에포크)."""
        small = cv2.resize(img, (64, 36)); hist = cv2.calcHist([cv2.cvtColor(small, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        cut = False
        if self.prev_small is not None:
            diff = float(np.abs(small.astype(np.int16) - self.prev_small.astype(np.int16)).mean())
            corr = cv2.compareHist(self.prev_hist, hist, cv2.HISTCMP_CORREL)
            cut = diff > 35 or corr < 0.5
        self.prev_small, self.prev_hist = small, hist
        if cut:
            self.epoch += 1
            self.relink = Relinker(**self.relink_kw); self.gate = self.new_ball_post(); self.poss = PossessionStream(self.alpha, self.N); self.recent = []; self.mem = {}
            if self.reid is not None:
                self.swap = AppearanceSwapper(self.swap_emb, **self.reid_kw)
        return cut

    def process(self, img, person_rows, ball_cands):
        """person_rows: [(raw_id, x, y, w, h, conf)], ball_cands: [[cx, cy, conf, w, h], ...] -> 한 프레임 결과 dict"""
        self.f += 1
        if self.pitch is not None:
            person_rows = self.pitch.keep(img, person_rows)
        rows = []; fids = []
        emb = self.emb_src.get('cur', {}) if self.emb_src is not None else {}
        self.relink.begin_frame([tid + self.epoch * self.ID_STRIDE for tid, *_ in person_rows])        # 이번 프레임에 이미 살아 있는 선수의 id를 새 트랙이 못 가져가게 보호
        for tid, x, y, w, h, c in person_rows:
            ok = None
            new = tid + self.epoch * self.ID_STRIDE not in self.relink.seen
            if self.relink_team and self.team.centers is not None and new:
                new_lab = self.team.instant(img, (x, y, w, h))          # 새 트랙: 팀이 다른 끊긴 트랙과는 이어붙이지 않음
                ok = lambda fid, new_lab=new_lab: teams_compatible(self.team.team(self.idmap.get(self.swap.m.get(fid, fid) if self.swap else fid)), new_lab)
            if self.app_tau is not None and new and tid in emb:        # 새 트랙: 외형이 너무 다른 끊긴 트랙과도 이어붙이지 않음 (--reid-track)
                ok_app = lambda fid, e=emb[tid]: fid not in self.mem or float(self.mem[fid] @ e) >= self.app_tau
                ok = ok_app if ok is None else (lambda fid, a=ok, b=ok_app: a(fid) and b(fid))
            fids.append(self.relink.update(self.f, tid + self.epoch * self.ID_STRIDE, x, y, w, h, ok=ok))
        if self.app_tau is not None:                                    # 이어붙인 번호마다 외형 평균(지수평균 0.9) 갱신
            for fid, (tid, *_r) in zip(fids, person_rows):
                if tid in emb:
                    m = self.mem.get(fid); m = emb[tid] if m is None else 0.9 * m + 0.1 * emb[tid]
                    self.mem[fid] = m / max(float(np.linalg.norm(m)), 1e-12)
        if isinstance(self.swap_emb, _FrameEmb):
            self.swap_emb.set([emb.get(tid) for tid, *_r in person_rows])
        if self.swap is not None:                                       # 겹쳤다 풀린 뒤 서로 바뀐 번호를 외형으로 되돌림 (판단한 프레임부터만 바꿈 = 실시간 가능)
            fids = self.swap.step(self.f, img, [(fid, x, y, w, h) for fid, (_t, x, y, w, h, _c) in zip(fids, person_rows)], active=self.shot == 'wide')
        app = {}                                                        # 화면 번호 -> 외형 벡터 (--reid-track, C5 외형 갤러리용)
        for fid, (_t, x, y, w, h, c) in zip(fids, person_rows):
            rows.append((self.idmap.setdefault(fid, len(self.idmap) + 1), x, y, w, h, c))      # 화면에 보이는 번호는 1,2,3.. 으로 작게
            if _t in emb:
                app[rows[-1][0]] = emb[_t]
        self.recent = (self.recent + [len(rows) >= self.min_players])[-10:]
        wide = sum(self.recent) >= 5 if len(self.recent) >= 5 else True        # 선수가 4명 이상 보이는 프레임이 절반 이상이면 와이드
        if wide != (self.shot == 'wide'):
            self.gate = self.new_ball_post(); self.poss = PossessionStream(self.alpha, self.N)
        self.shot = 'wide' if wide else 'other'
        if wide:
            self.team.update(img, [r[:5] for r in rows])
        ball = self.gate.step(ball_cands) if wide else None
        poss_ball = ball                                                # C4 에 주는 공 (기본: 화면에 표시하는 공과 같음)
        if self.c4_ball == 'internal' and wide and ball is None and getattr(self.gate, 'pos', None) is not None:
            poss_ball = (self.gate.pos[0], self.gate.pos[1])            # gate 가 화면엔 안 내보내도 내부에서 이어 가는 위치 (발밑에 가린 공)
        refs = {r[0] for r in rows if self.team.is_referee(r[0])}          # 심판은 화면·공 소유자 계산에서 뺌
        rows = [r for r in rows if r[0] not in refs]
        owner = self.poss.step([r[:5] for r in rows], (poss_ball[0], poss_ball[1]) if poss_ball else None)
        tracks = [] if not wide else [dict(track_id=int(t), bbox=[round(float(x), 1), round(float(y), 1), round(float(x + w), 1), round(float(y + h), 1)],
                       team_color=self.team.team(t), confidence=round(float(c), 3)) for t, x, y, w, h, c in rows]       # 와이드샷이 아니면 분석 안 함: 선수 박스도 내보내지 않음(클로즈업의 공/관중 오검출 방지)
        if ball is not None:
            ball_out = dict(cx=round(float(ball[0]), 1), cy=round(float(ball[1]), 1), conf=round(float(ball[2]), 3), owner_track_id=None if owner is None else int(owner))
        elif poss_ball is not None:             # --c4-ball internal: 화면엔 공을 안 그리지만 소유자는 알려 줌 (shown=False)
            ball_out = dict(cx=round(float(poss_ball[0]), 1), cy=round(float(poss_ball[1]), 1), conf=0.0, owner_track_id=None if owner is None else int(owner), shown=False)
        else:
            ball_out = None
        res = dict(frame_num=self.f, shot=self.shot, tracks=tracks, referee_ids=sorted(int(t) for t in refs), ball=ball_out)
        res['identity'] = {}
        if self.identify:
            if self._id_app and app:
                res['identity'] = self.identify(self.f, tracks, img, appearance=app) or {}
            else:
                res['identity'] = self.identify(self.f, tracks, img) or {}
        return res


def draw(img, res):
    owner = res['ball']['owner_track_id'] if res['ball'] else None
    for t in res['tracks']:
        x1, y1, x2, y2 = map(int, t['bbox']); col = TEAM_BGR.get(t['team_color'], (110, 110, 110))
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255) if t['track_id'] == owner else col, 4 if t['track_id'] == owner else 2)
        idn = res['identity'].get(t['track_id'], {})
        name = idn.get('player_name') if idn.get('identity_status') == 'confirmed' else None
        txt = f"#{t['track_id']} {name or '?'}"
        sc = max(0.6, img.shape[1] / 2400)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, sc, 2)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 6, y1), col, -1)
        cv2.putText(img, txt, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, sc, (255, 255, 255), 2)
    b = res['ball']
    if b and b.get('shown', True):
        cv2.circle(img, (int(b['cx']), int(b['cy'])), 14, (0, 255, 255), 2 if b['conf'] > 0.1 else 1)
    cv2.putText(img, f"frame {res['frame_num']}" + ('' if res.get('shot') == 'wide' else '  [non-wide shot: not analyzed]'), (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    return img


def run(video, out_dir, person_fn, ball_fn, max_frames=None, start=0, warm=150, write_video=True, identify=None, parallel=True, on_cut=None, team_kw=None, relink_team=True, pitch_filter=True, reid=None, reid_kw=None, ball_post='gate', ball_kw=None,
        relink_kw=None, app_tau=None, emb_src=None, c4_ball='internal', smooth_k=0, warp_src=None):
    """smooth_k > 0: 궤적 다듬기(TrackSmoother), 출력이 smooth_k 프레임 늦음. warp_src['cur'] = 이번 프레임 GMC 변환 (record_gmc 가 채움, 없으면 보정 없이)"""
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.exists(video):
        raise FileNotFoundError(f'영상 파일이 없음: {video}')
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f'영상을 열 수 없음(코덱/형식 문제): {video}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    P = Pipeline(warm=warm, identify=identify, team_kw=team_kw, relink_team=relink_team, pitch_filter=pitch_filter, reid=reid, reid_kw=reid_kw, ball_post=ball_post, ball_kw=ball_kw,
                 relink_kw=relink_kw, app_tau=app_tau, emb_src=emb_src, c4_ball=c4_ball); vw = None; T = defaultdict(float); n = 0
    S = TrackSmoother(smooth_k) if smooth_k > 0 else None
    pool = None
    if parallel:
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(max_workers=2)
    with open(os.path.join(out_dir, 'frames.jsonl'), 'w') as fj:
        def emit(res, img):
            nonlocal vw
            fj.write(json.dumps({k: v for k, v in res.items() if k != 'identity'}, ensure_ascii=False) + '\n')
            if write_video:
                if vw is None:
                    vw = cv2.VideoWriter(os.path.join(out_dir, 'overlay.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (img.shape[1], img.shape[0]))
                vw.write(draw(img, res))
        while True:
            ok, img = cap.read()
            if not ok or (max_frames and n >= max_frames):
                break
            if P.detect_cut(img) and on_cut:
                on_cut()
            t0 = time.time()
            if pool:                      # 선수 검출+추적과 공 검출을 동시에 (GPU가 겹쳐서 처리)
                fp, fb = pool.submit(person_fn, img), pool.submit(ball_fn, img)
                prow, bc = fp.result(), fb.result(); t1 = t2 = time.time(); T['person+ball(동시)'] += t1 - t0
            else:
                prow = person_fn(img); t1 = time.time(); bc = ball_fn(img); t2 = time.time()
                T['person+track'] += t1 - t0; T['ball'] += t2 - t1
            res = P.process(img, prow, bc)
            ready = S.push(res, img, warp_src.get('cur') if warp_src is not None else None) if S else [(res, img)]
            t3 = time.time()                                    # 시간 재기는 예전처럼 쓰기(json·영상) 전까지
            for r_out, im_out in ready:
                emit(r_out, im_out)
            T['post'] += t3 - t2; n += 1
            if n % 500 == 0:
                print(f'{n} frames, {n / sum(T.values()):.1f} FPS (모델+후처리, 영상 저장 제외)', flush=True)
        for r_out, im_out in (S.flush() if S else []):
            emit(r_out, im_out)
    if vw:
        vw.release()
    tot = sum(T.values()) or 1e-9
    print(f'완료: {n} frames | FPS {n / tot:.1f} | ' + ', '.join(f'{k} {1000 * v / max(n, 1):.1f}ms' for k, v in T.items()))
    return n


REID_TRACK_ARGS = dict(tracker_type='botsort', track_high_thresh=0.6, track_low_thresh=0.1, new_track_thresh=0.7, track_buffer=30,
                       match_thresh=0.7, fuse_score=True, gmc_method='sparseOptFlow', proximity_thresh=0.8, appearance_thresh=0.25,
                       with_reid=True, model='auto')


def make_reid_track(person, fb, reid, imgsz, half=True, conf=0.1, skip_low=False, **kw):
    """--reid-track 용 선수 검출+추적 함수. model.track 대신 predict → BoT-SORT(외형 벡터 연결)를 직접 부른다
    (c3_trackcache.track 과 같은 설정·순서). 반환 (person_fn, tracker, EMB). EMB['cur'] = {track id: 외형 벡터} (이번 프레임)
    skip_low: track_high_thresh 미만 검출(2차 매칭, IoU만 씀)에는 외형 벡터를 안 뽑음 (속도, c3_trackcache.track(embed_low=False)와 같음)"""
    from types import SimpleNamespace
    from ultralytics.trackers.bot_sort import BOTSORT
    targs = SimpleNamespace(**{**REID_TRACK_ARGS, **kw})
    tracker = BOTSORT(targs, frame_rate=30)
    skip_below = targs.track_high_thresh if skip_low else None
    EMB = {'cur': {}}

    class Enc:                                       # BoT-SORT가 검출마다 외형 벡터를 물어볼 때 답함. dets = [cx, cy, w, h, 프레임 안 번호]
        frame = {}; conf = None

        def inference(self, img, dets):
            if skip_below is not None:
                need = [k for k, d in enumerate(dets) if self.conf[int(d[-1])] >= skip_below]
                if len(need) < len(dets):
                    out = [None] * len(dets)
                    if need:
                        sub = self.inference_all(img, [dets[k] for k in need])
                        for k, e in zip(need, sub):
                            out[k] = e
                    return out
            return self.inference_all(img, dets)

        def inference_all(self, img, dets):
            E, ok = reid.embed(img, [(d[0] - d[2] / 2, d[1] - d[3] / 2, d[2], d[3]) for d in dets])
            out = []
            for k, d in enumerate(dets):
                i = int(d[-1])
                if ok[k]:
                    e = E[k] / max(float(np.linalg.norm(E[k])), 1e-12); self.frame[i] = e
                else:                                # 크롭이 너무 작아 벡터가 없음: 아무것과도 안 닮은 벡터
                    e = np.zeros(E.shape[1], np.float32); e[i % E.shape[1]] = 1
                out.append(e.copy())
            return out
    enc = Enc(); tracker.encoder = enc

    def person_fn(img):
        d = person.predict(img, conf=conf, imgsz=imgsz, classes=[0], half=half, verbose=False)[0].boxes
        if (d is None or len(d) == 0) and fb is not None:      # FP16이 가끔 검출을 통째로 놓침 -> 그 프레임만 FP32로 다시
            d = fb.predict(img, conf=conf, imgsz=imgsz, classes=[0], half=False, verbose=False)[0].boxes
        if d is None or len(d) == 0:                           # model.track 과 같이 검출이 없으면 추적기를 부르지 않음
            EMB['cur'] = {}; return []
        d = d.cpu().numpy()
        enc.frame = {}; enc.conf = d.conf
        tr = tracker.update(d, img)
        rows, cur = [], {}
        for t in tr:
            tid = int(t[4]); rows.append((tid, float(t[0]), float(t[1]), float(t[2] - t[0]), float(t[3] - t[1]), float(t[5])))
            e = enc.frame.get(int(t[7]))
            if e is not None:
                cur[tid] = e
        EMB['cur'] = cur
        return rows
    return person_fn, tracker, EMB


def main():
    logging.getLogger('ultralytics').addFilter(lambda r: "'half' is deprecated" not in r.getMessage())
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True); ap.add_argument('--out', default='out')
    ap.add_argument('--person-weights', required=True); ap.add_argument('--ball-weights', required=True)
    ap.add_argument('--max-frames', type=int); ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--warm', type=int, default=150, help='팀 색 학습에 쓰는 처음 프레임 수')
    ap.add_argument('--no-video', action='store_true')
    ap.add_argument('--no-identity', action='store_true', help='C5(이름 식별)를 끔. 속도를 C5 있을 때와 없을 때로 나눠 재려는 용도')
    ap.add_argument('--team-l-weight', type=float, default=0.4, help='팀 색 구분에서 밝기(L) 비중 (1.0 = 예전 방식)')
    ap.add_argument('--referee-hsv', default=None, help="심판 옷 색 'H최소,H최대,S최소' (예: 70,100,115). 지정하면 그 색의 사람은 심판으로 보고 뺌")
    ap.add_argument('--no-green-mask', action='store_true', help='잔디 픽셀 제외를 끔')
    ap.add_argument('--person-conf', type=float, default=0.25, help='선수 검출/추적 시작 최소 신뢰도 (낮추면 약하게 보이는 선수도 잡지만 오검출도 늘어남)')
    ap.add_argument('--person-imgsz', type=int, default=1280, help='선수 검출 입력 해상도 (키우면 작은 선수를 더 잡지만 느려짐)')
    ap.add_argument('--no-pitch-filter', action='store_true', help='경기장 밖 사람 거르기를 끔(기본: 켬)')
    ap.add_argument('--no-relink-team', action='store_true', help='재연결의 팀 조건을 끔(기본: 켬. 팀이 확실히 다르면 이어붙이지 않음, 실제 추적 출력 팀 정확도 93.7→94.9%%)')
    ap.add_argument('--no-fp32-fallback', action='store_true', help='FP16이 검출을 놓친 프레임을 FP32로 다시 검출하는 기능을 끔(기본: 켬)')
    ap.add_argument('--fp32', action='store_true', help='FP16 대신 FP32 (기본은 FP16)')
    ap.add_argument('--serial', action='store_true', help='선수/공 검출을 동시에 안 하고 순서대로')
    ap.add_argument('--ball-post', choices=['gate', 'traj'], default='gate', help='공 후처리: gate=문턱값+거리 제한(기본), traj=최근 5프레임 궤적 이어붙이기. C2 공 위치(L2 거리, 같은 허위경보)에서 gate가 traj보다 +2~3%%p 높고 후보 상한(conf>=0.3)에 이미 닿아서 gate를 기본으로 함. C4 공 소유자는 두 방식 차이가 오차(±6~7%%p) 안 (실험 기록: C2_L2거리기준_baseline_gate_궤적_같은허위경보 문서)')
    ap.add_argument('--ball-hold', type=int, default=6, help='gate: 공을 놓친 뒤 내부 외삽을 이어가는 최대 프레임 (예전 3)')
    ap.add_argument('--c4-ball', choices=['display', 'internal'], default='internal', help="C4 공 소유자에 줄 공: internal=gate 가 놓친 뒤 내부에서 이어 가는 위치(hold 6프레임)까지 씀(기본, 11/14), display=화면에 표시하는 공만. "
                    "SNMOT 라벨 test 77.6→82.3%%, val 90.8→93.0%% (구간 짝 비교 아래쪽 끝 0, None 프레임 정확도 그대로. 실험: c4/c4_ball_source.py)")
    ap.add_argument('--ball-hold-emit', type=int, default=1, help='gate: 놓친 뒤 화면에 내보내는 외삽 프레임 수. -1이면 hold 전부 내보냄(예전 동작). 6/1은 C2 평가용 29개에서 같은 허위경보 기준 15px +1.8~2.8 퍼센트포인트 (실험 기록: C2_gate2 문서)')
    ap.add_argument('--reid-weights', default=None, help='선수 외형 임베딩 가중치(.pt). 주면 --reid-track(외형으로 매칭·재연결)과 겹친 뒤 번호 되돌리기를 켬 (11/13 기준 평가용 35개 HOTA 64.61→67.84). 안 주면 둘 다 끔')
    ap.add_argument('--reid-margin', type=float, default=0.25, help='번호를 바꾸는 기준: 서로 바꾼 쪽이 이만큼 더 닮아야 함 (작을수록 자주 바꿈)')
    ap.add_argument('--reid-stride', type=int, default=2, help='외형 벡터를 몇 프레임마다 뽑을지 (크면 빠르지만 판단 자료가 줄어듦)')
    ap.add_argument('--reid-track', action='store_true', help='(--reid-weights 를 주면 기본으로 켜짐) C3 11/13: 외형 벡터를 BoT-SORT 매칭에도 씀(appearance 0.25, proximity 0.8) + conf 0.1~0.6 검출은 기존 트랙 잇기(2차 매칭)에만 + 재연결 외형 조건 0.25, T=120. '
                    'SoccerNet 평가용 35개 HOTA 64.61→67.84, IDF1 75.53→79.96 (낮은 conf 외형 생략 포함, 실험 기록: c3/c3_trackcache.py). 처음 보는 경기 1500프레임 42.7→43.9ms/프레임. 켜면 --person-conf는 무시(0.1 고정)')
    ap.add_argument('--no-reid-track', action='store_true', help='--reid-weights 를 줘도 예전 추적(BoT-SORT 0.7/0.7, 외형은 겹친 뒤 되돌리기에만)을 씀')
    ap.add_argument('--reid-skip-low', action='store_true', help='(11/13부터 기본) --reid-track에서 conf 0.6 미만 검출(2차 매칭, IoU만 씀)에는 외형 벡터를 안 뽑음. '
                    '평가용 35개 HOTA 67.66→67.84, IDF1 79.60→79.96, 처음 보는 경기 45.7→43.9ms/프레임')
    ap.add_argument('--reid-embed-low', action='store_true', help='--reid-track에서 낮은 conf 검출에도 외형 벡터를 뽑음 (--reid-skip-low 이전 동작, 느림)')
    ap.add_argument('--smooth-k', type=int, default=3, help='(11/16부터 기본 3) C3 궤적 다듬기: 선수 박스를 앞뒤 k프레임 같은 번호 박스로 직선 맞춤 (카메라 움직임 보정). 화면·frames.jsonl 이 k프레임 늦게 나감. '
                    '0=끔. 3 이면 SoccerNet 평가용 35개 HOTA 67.84→68.46, IDF1 79.96→80.09, IDSW 1009→848 (이 파이프라인과 같은 방식, 0.12초 지연. '
                    '실험 기록: c3/c3_seqtrack.py smooth_tracks, c3_eval_trackcache 셀 11·12)')
    ap.add_argument('--no-reid-swap', action='store_true', help='--reid-track에서 외형 되돌리기(겹친 뒤 번호 되돌리기)를 끔. 평가용 35개 HOTA 67.66→67.50, 대신 조금 빠름')
    a = ap.parse_args()
    if a.reid_track and not a.reid_weights:
        ap.error('--reid-track 에는 --reid-weights 가 필요함')
    a.reid_track = bool(a.reid_weights) and not a.no_reid_track         # 11/13부터 외형 가중치를 주면 기본으로 켬
    a.reid_skip_low = not a.reid_embed_low                              # 11/13부터 기본: 더 빠르고 정확도도 조금 높음
    from ultralytics import RTDETR
    person, ball = RTDETR(a.person_weights), RTDETR(a.ball_weights)
    os.makedirs(a.out, exist_ok=True)
    yaml = C.write_tracker_yaml(os.path.join(a.out, 'botsort.yaml'), with_reid=False)
    if a.person_conf != 0.25:       # 새 track을 시작하는 기준도 같이 낮춤 (안 그러면 conf만 낮춰도 새 선수는 못 잡음)
        t = open(yaml).read().replace('track_high_thresh: 0.25', f'track_high_thresh: {a.person_conf}').replace('new_track_thresh: 0.25', f'new_track_thresh: {a.person_conf}')
        t = t.replace('track_low_thresh: 0.1', f'track_low_thresh: {min(0.1, a.person_conf)}'); open(yaml, 'w').write(t)
    names = getattr(ball, 'names', None) or {}
    hit = [k for k, v in names.items() if str(v).lower() == 'ball']
    ball_cls = hit[0] if hit else (0 if len(names) <= 1 else 1)

    fb = RTDETR(a.person_weights) if (not a.fp32 and not a.no_fp32_fallback) else None

    def person_fn(img):
        r = person.track(img, persist=True, tracker=yaml, conf=a.person_conf, imgsz=a.person_imgsz, classes=[0], half=not a.fp32, verbose=False)[0]
        if r.boxes is None or r.boxes.id is None:
            if fb is not None:          # FP16이 가끔 검출을 통째로 놓침(박스 0개) -> 그 프레임만 FP32로 다시 검출해서 같은 추적기에 넣음
                try:
                    d = fb.predict(img, conf=a.person_conf, imgsz=a.person_imgsz, classes=[0], half=False, verbose=False)[0].boxes
                    if len(d):
                        tr = person.predictor.trackers[0].update(d.cpu().numpy(), img)
                        return [(int(t[4]), float(t[0]), float(t[1]), float(t[2] - t[0]), float(t[3] - t[1]), float(t[5])) for t in tr]
                except Exception as e:
                    print('FP32 재검출 실패(무시):', e, flush=True)
            return []
        xyxy = r.boxes.xyxy.cpu().numpy(); ids = r.boxes.id.cpu().numpy().astype(int); sc = r.boxes.conf.cpu().numpy()
        return [(int(t), b[0], b[1], b[2] - b[0], b[3] - b[1], float(s)) for b, t, s in zip(xyxy, ids, sc)]

    def ball_fn(img):
        r = ball.predict(img, imgsz=1536, conf=0.05, half=not a.fp32, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        xyxy = r.boxes.xyxy.cpu().numpy(); cf = r.boxes.conf.cpu().numpy(); cl = r.boxes.cls.cpu().numpy()
        c = [[float((b[0] + b[2]) / 2), float((b[1] + b[3]) / 2), float(s), float(b[2] - b[0]), float(b[3] - b[1])]
             for b, s, k in zip(xyxy, cf, cl) if int(k) == int(ball_cls)]
        return sorted(c, key=lambda x: -x[2])[:5]

    reid = ReIDEmbedder(a.reid_weights) if a.reid_weights else None
    EMB = None; track_kw = {}
    if a.reid_track:
        person_fn, tracker, EMB = make_reid_track(person, fb, reid, a.person_imgsz, half=not a.fp32, skip_low=a.reid_skip_low)
        track_kw = dict(relink_kw=dict(T=120), app_tau=0.25, emb_src=EMB)
        print('C3 --reid-track: 외형 매칭 + 낮은 conf 2차 매칭 + 재연결 외형 조건' + (' (외형 되돌리기 끔)' if a.no_reid_swap else '') + (' (낮은 conf 검출 외형 생략)' if a.reid_skip_low else ''), flush=True)
    WARP = None
    if a.smooth_k > 0:                              # 궤적 다듬기: 추적기가 이번 프레임에 계산한 카메라 움직임을 받아 둠
        WARP = {'cur': None}; _person_fn = person_fn

        def person_fn(img):
            WARP['cur'] = None                      # 검출이 없어 추적기를 안 부른 프레임 = 카메라 움직임 모름(보정 없이)
            out = _person_fn(img)
            for t in ([tracker] if a.reid_track else (getattr(getattr(person, 'predictor', None), 'trackers', None) or [])):
                record_gmc(t, WARP)                 # 처음 한 번 감쌈 (첫 프레임 GMC 는 원래 변환 없음)
            return out
        print(f'C3 궤적 다듬기: 앞뒤 {a.smooth_k}프레임 (출력 {a.smooth_k}프레임 지연)', flush=True)
    identify = None
    sys.path.insert(0, HERE)
    try:
        if a.no_identity: raise ImportError
        from identity import identify as identify          # 민수가 만드는 신원 모듈 (없으면 '?' 표시)
    except ImportError:
        pass
    def on_cut():                                   # 장면이 바뀌면 BoT-SORT 상태도 초기화
        pr = getattr(person, 'predictor', None)
        for t in (getattr(pr, 'trackers', None) or []):
            t.reset()
        if a.reid_track:
            tracker.reset()
    run(a.video, a.out, person_fn, ball_fn, a.max_frames, a.start, a.warm, not a.no_video, identify, parallel=not a.serial, on_cut=on_cut,
        relink_team=not a.no_relink_team,
        pitch_filter=not a.no_pitch_filter,
        reid=None if (a.reid_track and a.no_reid_swap) else reid, reid_kw=dict(margin=a.reid_margin, stride=a.reid_stride), ball_post=a.ball_post, c4_ball=a.c4_ball, **track_kw,
        ball_kw=dict(hold=a.ball_hold, hold_emit=None if a.ball_hold_emit < 0 else a.ball_hold_emit), smooth_k=a.smooth_k, warp_src=WARP,
        team_kw=dict(l_weight=a.team_l_weight, mask_green=not a.no_green_mask,
                     referee_hsv=tuple(float(v) for v in a.referee_hsv.split(',')) if a.referee_hsv else None))


if __name__ == '__main__':
    main()
