"""
[기본값 = 실제 추적 결과(번호 섞임 포함, SNMOT 9개, 박스 57,491개)에서 화면 팀 표시가 가장 많이 맞은 설정: 상체 색 + 잔디 제외 + 밝기 0.4배
 + k=3 군집(가장 큰 둘=두 팀, 가장 작은 하나=심판/골키퍼 'other') + 번호별 투표를 매 프레임 0.98배로 감쇠 -> 93.7%
 (평생 투표 86.76 / 최근 45프레임 91.78 / 감쇠 0.97 92.17 / k=3+평생 88.0).
 정답 박스(번호가 안 섞임)로 재면 평생 투표가 100%로 가장 좋지만, 실제 추적에서는 번호가 다른 사람에게 넘어가 옛 투표가 남기 때문에 감쇠가 유리함.
 legs/trim/other_upper/track_median 옵션은 오히려 낮아져서 기본 끔.]
C3 팀 구분 (사전 등록 없이): 처음 warm 프레임 동안 선수 상체 색(Lab)을 모아 KMeans(k=2)로 두 팀으로 묶는다.
  밝은 쪽(L 큼) = team0, 어두운 쪽 = team1. 어느 팀 색에서도 멀면(자기 팀 색 90% 분위 거리의 other_mult배 초과) 'other'
  (골키퍼·심판). warm 이후에는 프레임마다 가장 가까운 팀에 투표 → track별 다수결. warm 전에는 None.
  evaluate_team_unsup()로 GT 팀 라벨과 비교해 정확도를 잴 수 있다.
"""
from collections import Counter, defaultdict, deque
import numpy as np
import cv2
import c3_baseline as C


class TeamAssigner:
    def __init__(self, warm=150, k=2, other_mult=1.8, seed=0, l_weight=0.4, mask_green=True, legs=False, trim=None, other_upper=False, track_median=False, hist_len=90, vote_window=None, referee_hsv=None, ref_frac=0.2, vote_decay=0.98, cluster3=True, other_max_frac=0.15):
        """vote_window: track 번호별로 '최근 N프레임'의 판정만 다수결 (None이면 처음부터 전부). 추적기가 번호를 바꿔 붙여도 N프레임 안에 새 사람 색으로 따라감.
        track_median: track마다 최근 hist_len개 색의 중앙값으로 팀을 한 번에 판정 (프레임별 투표보다 그림자·가림에 덜 흔들림).
        other_upper: 'other'(심판·골키퍼) 판정은 셔츠(상체) 색 거리만으로 한다. 심판은 반바지가 검정이라 팀과 같아서 반바지까지 합치면 거리가 희석됨.
        legs: 상체+다리(반바지) 색을 같이 본다 (오프라인 실험에서 상체만 89% -> 상체+다리 93~95%).
        trim: 군집 중심을 구할 때 '자기 중심 거리가 중앙값의 trim배 넘는 점'(심판·골키퍼 등)을 빼고 다시 구한다. None이면 끔.
        other_mult: 팀 색에서 (정리된 점들의 95% 분위 거리)의 몇 배보다 멀면 'other' (심판·골키퍼)"""
        self.warm, self.k, self.other_mult, self.seed = warm, k, other_mult, seed
        self.lw, self.mask_green, self.legs, self.trim, self.other_upper = l_weight, mask_green, legs, trim, other_upper
        self.referee_hsv, self.ref_frac = referee_hsv, ref_frac      # (H 최소, H 최대, S 최소): 이 색이 상체의 ref_frac 이상이면 심판
        self.ref_recent = defaultdict(lambda: deque(maxlen=15)); self.ref_cnt = Counter(); self.ref_seen = Counter()
        self.cluster3, self.other_center, self.other_max_frac = cluster3, None, other_max_frac     # cluster3: k=3 군집 후 가장 큰 둘=두 팀, 가장 작은 하나=심판/골키퍼('other') (논문들의 방식)
        self.vote_decay = vote_decay; self.score = defaultdict(lambda: np.zeros(3))      # vote_decay=0.97이면 매 프레임 이전 투표를 0.97배(반감기 약 23프레임)
        self.vote_window = vote_window; self.recent = defaultdict(lambda: deque(maxlen=self.vote_window or 1))
        self.thr_up = None; self.track_median, self.hist_len = track_median, hist_len
        self.hist = defaultdict(lambda: deque(maxlen=self.hist_len))
        self.n = 0; self.buf = []; self.centers = None; self.names = None; self.thr = None
        self.votes = defaultdict(Counter)

    def _region(self, img, box, ya, yb):
        x, y, w, h = box; H, W = img.shape[:2]
        x0 = int(max(0, x + 0.25 * w)); x1 = int(min(W, x + 0.75 * w)); y0 = int(max(0, y + ya * h)); y1 = int(min(H, y + yb * h))
        if x1 - x0 < 3 or y1 - y0 < 3:
            return None
        crop = img[y0:y1, x0:x1]
        px = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        if self.mask_green:
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
            green = (hsv[:, 0] >= 30) & (hsv[:, 0] <= 70) & (hsv[:, 1] > 60)      # 잔디(노란빛 초록). 심판 청록 셔츠(H 약 80~95)는 지우지 않도록 범위를 좁힘
            if (~green).sum() >= max(6, 0.15 * len(px)):
                px = px[~green]
        c = np.median(px, axis=0); c[0] *= self.lw
        return c

    def _color(self, img, box):
        """상체(높이 10~45%) [+ 다리(50~80%)] 색(Lab). 잔디 픽셀 제외, 밝기(L)는 l_weight배."""
        up = self._region(img, box, 0.10, 0.45)
        if up is None:
            return None
        if not self.legs:
            return up
        lg = self._region(img, box, 0.50, 0.80)
        return np.concatenate([up, up if lg is None else lg])

    def _fit(self):
        from sklearn.cluster import KMeans
        X = np.array([c for _, c in self.buf], dtype=np.float32)
        Xs = X if len(X) <= 6000 else X[np.random.default_rng(self.seed).choice(len(X), 6000, replace=False)]
        km3 = KMeans(n_clusters=3, n_init=5, random_state=self.seed).fit(Xs) if self.cluster3 else None
        if km3 is not None and np.sort(np.bincount(km3.labels_, minlength=3))[0] / len(Xs) >= self.other_max_frac:
            km3 = None            # 세 번째 군집이 너무 크면 심판이 아니라 팀이 갈라진 것 -> k=2로 되돌림
        if km3 is not None:
            sizes = np.bincount(km3.labels_, minlength=3); big = list(np.argsort(-sizes)[:2]); oth = int(np.argsort(-sizes)[2])
            big = sorted(big, key=lambda i: -km3.cluster_centers_[i][0])               # 밝은 쪽이 team0
            self.centers = km3.cluster_centers_[big]; self.other_center = km3.cluster_centers_[oth]
            d = np.linalg.norm(Xs[:, None, :] - self.centers[None], axis=2)
            self.thr = np.array([np.percentile(d[km3.labels_ == big[i], i], 95) * self.other_mult if (km3.labels_ == big[i]).any() else np.inf for i in range(2)])
            self.thr_up = None
            self.names = {0: 'team0', 1: 'team1', -1: 'other'}
            for tid, c in self.buf:
                self._vote(tid, self._nearest(c))
            self.buf = []
            return
        km = KMeans(n_clusters=self.k, n_init=5, random_state=self.seed).fit(Xs)
        C0 = km.cluster_centers_.copy()
        keep = np.ones(len(Xs), bool)
        if self.trim:                                    # 이상치(심판·골키퍼)를 빼고 중심을 다시 구함
            for _ in range(2):
                d = np.linalg.norm(Xs[:, None, :] - C0[None], axis=2); lab = d.argmin(1); dm = d[np.arange(len(Xs)), lab]
                keep = np.zeros(len(Xs), bool)
                for i in range(self.k):
                    m = lab == i
                    if m.any():
                        keep |= m & (dm <= self.trim * np.median(dm[m]))
                for i in range(self.k):
                    m = keep & (lab == i)
                    if m.sum() >= 5:
                        C0[i] = Xs[m].mean(0)
        order = sorted(range(self.k), key=lambda i: -C0[i][0])      # 밝은 쪽부터 team0, team1, ...
        self.centers = C0[order]
        d = np.linalg.norm(Xs[:, None, :] - self.centers[None], axis=2); lab = d.argmin(1); dm = d[np.arange(len(Xs)), lab]
        self.thr = np.array([np.percentile(dm[keep & (lab == i)], 95) * self.other_mult if (keep & (lab == i)).any() else np.inf
                             for i in range(self.k)])
        du = np.linalg.norm(Xs[:, None, :3] - self.centers[None, :, :3], axis=2)          # 상체 3차원만의 거리
        self.thr_up = np.array([np.percentile(du[keep & (lab == i), i], 95) * self.other_mult if (keep & (lab == i)).any() else np.inf
                                for i in range(self.k)])
        self.names = {i: f'team{i}' for i in range(self.k)}; self.names[-1] = 'other'
        for tid, c in self.buf:
            self._vote(tid, self._nearest(c))
        self.buf = []

    def _nearest(self, c):
        d = np.linalg.norm(self.centers - c, axis=1); i = int(np.argmin(d))
        if self.other_center is not None and np.linalg.norm(self.other_center - c) < d[i]:
            return -1
        if self.other_upper and self.legs and len(c) >= 6 and self.thr_up is not None:
            return i if np.linalg.norm(self.centers[i][:3] - c[:3]) <= self.thr_up[i] else -1
        return i if d[i] <= self.thr[i] else -1

    def _ref_share(self, img, box):
        x, y, w, h = box; H, W = img.shape[:2]
        x0 = int(max(0, x + 0.25 * w)); x1 = int(min(W, x + 0.75 * w)); y0 = int(max(0, y + 0.10 * h)); y1 = int(min(H, y + 0.45 * h))
        if x1 - x0 < 3 or y1 - y0 < 3:
            return None
        hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV).reshape(-1, 3)
        lo, hi, smin = self.referee_hsv
        return float(((hsv[:, 0] >= lo) & (hsv[:, 0] <= hi) & (hsv[:, 1] > smin)).mean())

    def instant(self, img, box):
        """이 박스 한 장의 색만으로 본 팀 ('team0'/'team1'/'other'), 아직 모르면 None. 재연결에서 새 트랙의 팀을 미리 알아볼 때 사용."""
        if self.centers is None:
            return None
        c = self._color(img, box)
        return None if c is None else self.names[self._nearest(c)]

    def is_referee(self, tid):
        """한 번 심판 색으로 5번 이상 잡히고 그 비율이 25% 이상이면 계속 심판(프레임마다 깜빡이는 것 방지). 아니면 최근 판정 다수결."""
        rc, sn = self.ref_cnt[tid], self.ref_seen[tid]
        if rc >= 5 and rc / max(sn, 1) >= 0.25:
            return True
        d = self.ref_recent.get(tid)
        return bool(d) and len(d) >= 2 and sum(d) > len(d) / 2

    def _add(self, tid, c):
        self.hist[tid].append(c)
        if self.centers is None:
            self.buf.append((tid, c))
        else:
            self._vote(tid, self._nearest(c))

    def _vote(self, tid, lb):
        self.votes[tid][lb] += 1; self.recent[tid].append(lb)
        if self.vote_decay:
            sc = self.score[tid]; sc *= self.vote_decay; sc[2 if lb < 0 else lb] += 1

    def _end_frame(self):
        self.n += 1
        if self.centers is None and self.n >= self.warm and len(self.buf) >= self.k * 10:
            self._fit()

    def update(self, img, rows):
        """rows = [(tid, x, y, w, h), ...]"""
        for tid, x, y, w, h in rows:
            if self.referee_hsv is not None:
                sh = self._ref_share(img, (x, y, w, h))
                if sh is not None:
                    self.ref_recent[tid].append(sh >= self.ref_frac); self.ref_seen[tid] += 1; self.ref_cnt[tid] += int(sh >= self.ref_frac)
                    if sh >= self.ref_frac:          # 심판 색이면 팀 학습·투표에서 뺌
                        continue
            c = self._color(img, (x, y, w, h))
            if c is not None:
                self._add(tid, c)
        self._end_frame()

    def team(self, tid):
        if self.is_referee(tid):
            return 'referee'
        if self.centers is None:
            return None
        if self.track_median and tid in self.hist and len(self.hist[tid]):
            return self.names[self._nearest(np.median(np.array(self.hist[tid]), axis=0))]
        if self.vote_decay and tid in self.score:
            i = int(np.argmax(self.score[tid])); return self.names[-1 if i == 2 else i]
        if self.vote_window and self.recent.get(tid):
            return self.names[Counter(self.recent[tid]).most_common(1)[0][0]]
        v = self.votes.get(tid)
        if not v:
            return None
        return self.names[v.most_common(1)[0][0]]


def evaluate_team_unsup(seq_dirs, k=2, warm=150, other_mult=1.8, max_frames=750, step=1, roles=('player',), verbose=True, l_weight=0.4, mask_green=True, legs=False, trim=None, other_upper=False, track_median=False, vote_window=None):
    """GT 박스(선수)에 TeamAssigner를 적용해 색 묶기만의 정확도를 잰다. 시퀀스마다 team0/1 <-> left/right 중 맞는 쪽으로 대응.
    반환: track 가중 정확도 % (other는 틀림으로 계산), 시퀀스별 결과"""
    import os, cv2
    tot = ok = oth = 0; per = {}
    for sd in seq_dirs:
        si = C.read_seqinfo(sd); gt, info = C.read_gt(sd, keep_roles=roles)
        TA = TeamAssigner(warm, k, other_mult, l_weight=l_weight, mask_green=mask_green, legs=legs, trim=trim, other_upper=other_upper, track_median=track_median, vote_window=vote_window)
        for fr in range(1, min(si['seqLength'], max_frames) + 1, step):
            img = cv2.imread(os.path.join(sd, si['imDir'], f'{fr:06d}{si["imExt"]}'))
            if img is None:
                continue
            rows = [(int(r[1]), r[2], r[3], r[4], r[5]) for r in gt[gt[:, 0] == fr]]
            TA.update(img, rows)
        tids = [t for t in info if info[t]['role'] in roles and info[t]['team'] in ('left', 'right') and t in TA.votes]
        pred = {t: TA.team(t) for t in tids}
        best = 0
        for m in ({'team0': 'left', 'team1': 'right'}, {'team0': 'right', 'team1': 'left'}):
            best = max(best, sum(m.get(pred[t]) == info[t]['team'] for t in tids))
        n_oth = sum(pred[t] == 'other' for t in tids)
        tot += len(tids); ok += best; oth += n_oth
        per[si['name']] = (len(tids), round(100 * best / max(len(tids), 1), 1), n_oth)
    acc = round(100 * ok / max(tot, 1), 2)
    if verbose:
        print(f'k={k} other_mult={other_mult} L가중치={l_weight} 잔디제외={mask_green} 다리={legs} trim={trim}: 팀 정확도 {acc}% (tracks {tot}, other로 분류 {oth})')
    return acc, per


def evaluate_team_tracked(seq_dirs, track_dir, configs, warm=150, max_frames=750, roles=('player',), iou_thr=0.5, **featkw):
    """실제 추적 결과(track_dir/<시퀀스>.txt: frame,id,x,y,w,h,...)에 TeamAssigner를 적용해,
    '그 프레임에 화면에 보일 팀 표시'가 정답 팀과 맞는 비율을 잰다. 추적기가 번호를 섞는 문제까지 포함됨.
    configs: {이름: TeamAssigner 옵션 dict}. 색 특징은 한 번만 뽑고 투표 방식만 바꿔서 비교한다.
    반환: {이름: (정확도 %, 평가한 박스 수)}"""
    import os, cv2
    tot = {n: [0, 0] for n in configs}
    for sd in seq_dirs:
        si = C.read_seqinfo(sd); gt, info = C.read_gt(sd, keep_roles=roles)
        tp = os.path.join(track_dir, si['name'] + '.txt')
        if not os.path.exists(tp) or os.path.getsize(tp) == 0:
            continue
        trk = np.loadtxt(tp, delimiter=',', ndmin=2)
        base = TeamAssigner(warm=10 ** 9, **featkw)
        feats, gtt = [], []
        for fr in range(1, min(si['seqLength'], max_frames) + 1):
            img = cv2.imread(os.path.join(sd, si['imDir'], f'{fr:06d}{si["imExt"]}'))
            tr = trk[trk[:, 0] == fr]; g = gt[gt[:, 0] == fr]
            f_, m_ = [], {}
            for r in tr:
                tid = int(r[1]); box = (r[2], r[3], r[4], r[5])
                c = base._color(img, box) if img is not None else None
                f_.append((tid, c))
                best, bi = 0, None
                for q in g:
                    v = C.iou_xywh(box, (q[2], q[3], q[4], q[5]))
                    if v > best: best, bi = v, int(q[1])
                if bi is not None and best >= iou_thr and info.get(bi, {}).get('team') in ('left', 'right'):
                    m_[tid] = info[bi]['team']
            feats.append(f_); gtt.append(m_)
        for name, kw in configs.items():
            TA = TeamAssigner(warm=warm, **kw); cnt = {}
            for f_, m_ in zip(feats, gtt):
                for tid, c in f_:
                    if c is not None: TA._add(tid, c)
                TA._end_frame()
                if TA.centers is None: continue
                for tid, gteam in m_.items():
                    lab = TA.team(tid)
                    cnt[(lab, gteam)] = cnt.get((lab, gteam), 0) + 1
            n = sum(cnt.values())
            best = max(sum(v for (lab, gt_), v in cnt.items() if mp.get(lab) == gt_) for mp in ({'team0': 'left', 'team1': 'right'}, {'team0': 'right', 'team1': 'left'}))
            tot[name][0] += best; tot[name][1] += n
    return {n: (round(100 * a / max(b, 1), 2), b) for n, (a, b) in tot.items()}


def teams_compatible(old, new):
    """둘 다 'team0'/'team1'로 확실한데 서로 다르면 False. 모르거나 other/referee면 True(막지 않음)."""
    return not (old in ('team0', 'team1') and new in ('team0', 'team1') and old != new)


def relink_with_team(seq_dir, src_txt, dst_txt, use_team=True, **team_kw):
    """원본 추적 txt를 읽어 (팀이 다르면 이어붙이지 않는) 재연결 + 팀 구분을 프레임 순서대로 돌려 새 txt로 저장.
    use_team=False면 팀 조건 없이 기존 재연결과 같다. 이미지를 읽으므로 시퀀스당 수십 초 걸림."""
    import os, cv2
    from c3_relink import Relinker
    si = C.read_seqinfo(seq_dir)
    raw = np.loadtxt(src_txt, delimiter=',', ndmin=2) if os.path.getsize(src_txt) else np.zeros((0, 7))
    rl = Relinker(); rl.next_id = int(raw[:, 1].max()) + 1 if len(raw) else 1
    TA = TeamAssigner(**team_kw); out = []
    for fr in range(1, si['seqLength'] + 1):
        rows = raw[raw[:, 0] == fr]
        if not len(rows):
            continue
        img = cv2.imread(os.path.join(seq_dir, si['imDir'], f'{fr:06d}{si["imExt"]}'))
        fids = []
        rl.begin_frame(rows[:, 1])              # 이번 프레임에 이미 살아 있는 선수의 id를 새 트랙이 못 가져가게 보호 (파이프라인과 같은 처리)
        for r in rows:
            box = (r[2], r[3], r[4], r[5])
            ok = None
            if use_team and img is not None and TA.centers is not None:
                new_lab = TA.instant(img, box)
                ok = lambda fid, new_lab=new_lab: teams_compatible(TA.team(fid), new_lab)
            fid = rl.update(fr, r[1], *box, ok=ok); fids.append(fid)
            o = r.copy(); o[1] = fid; out.append(o)
        if img is not None:
            TA.update(img, [(f, r[2], r[3], r[4], r[5]) for f, r in zip(fids, rows)])
    os.makedirs(os.path.dirname(dst_txt), exist_ok=True)
    with open(dst_txt, 'w') as f:
        for r in out:
            f.write(f'{int(r[0])},{int(r[1])},{r[2]:.6f},{r[3]:.6f},{r[4]:.6f},{r[5]:.6f},' + ','.join(f'{v:g}' for v in r[6:]) + '\n')


def evaluate_relink_team(seq_dirs, raw_dir, configs, warm=150, max_frames=750, roles=('player',), iou_thr=0.5, **featkw):
    """원본 추적(raw_dir/<시퀀스>.txt) -> 재연결(Relinker) -> 팀 판정 순서를 파이프라인과 똑같이 돌려서
    '화면 팀 표시 정확도'와 'ID 바뀜 횟수(정답 선수 기준, 근사)'를 잰다.
    configs: {이름: dict(team_ok=True/False, + TeamAssigner 옵션)}.  team_ok=True면 새 track을 옛 track에 이을 때
    새 박스의 즉시 팀 판정과 옛 track의 팀이 다르면(둘 다 팀으로 판정된 경우) 잇지 않는다 (SoccerNet GSR 최고 성능 논문 방식).
    반환: {이름: (팀 정확도 %, ID 바뀜 수, 평가한 박스 수)}"""
    import os, cv2
    from c3_relink import Relinker
    tot = {n: [0, 0, 0] for n in configs}
    for sd in seq_dirs:
        si = C.read_seqinfo(sd); gt, info = C.read_gt(sd, keep_roles=roles)
        tp = os.path.join(raw_dir, si['name'] + '.txt')
        if not os.path.exists(tp) or os.path.getsize(tp) == 0:
            continue
        trk = np.loadtxt(tp, delimiter=',', ndmin=2)
        base = TeamAssigner(warm=10 ** 9, **featkw); frames = []
        for fr in range(1, min(si['seqLength'], max_frames) + 1):
            img = cv2.imread(os.path.join(sd, si['imDir'], f'{fr:06d}{si["imExt"]}'))
            g = gt[gt[:, 0] == fr]; rows = []
            for r in trk[trk[:, 0] == fr]:
                box = (r[2], r[3], r[4], r[5]); c = base._color(img, box) if img is not None else None
                best, bi = 0, None
                for q in g:
                    v = C.iou_xywh(box, (q[2], q[3], q[4], q[5]))
                    if v > best: best, bi = v, int(q[1])
                gid = bi if (bi is not None and best >= iou_thr) else None
                rows.append((int(r[1]), box, c, gid, info.get(gid, {}).get('team') if gid is not None else None))
            frames.append((fr, rows))
        for name, kw in configs.items():
            kw = dict(kw); team_ok = kw.pop('team_ok', False)
            RL = Relinker(); TA = TeamAssigner(warm=warm, **kw); cnt = {}; last = {}; idsw = 0
            for fr, rows in frames:
                RL.begin_frame([r_[0] for r_ in rows])              # 파이프라인과 같은 처리: 살아 있는 선수의 id 보호
                for raw, box, c, gid, gteam in rows:
                    ok = None
                    if team_ok and raw not in RL.seen and TA.centers is not None and c is not None:
                        lb = TA._nearest(c)
                        if lb >= 0:
                            want = TA.names[lb]
                            ok = (lambda w_: (lambda fid: TA.team(fid) not in ('team0', 'team1') or TA.team(fid) == w_))(want)
                    fid = RL.update(fr, raw, *box, ok=ok)
                    if c is not None: TA._add(fid, c)
                    if gid is not None:
                        if gid in last and last[gid] != fid: idsw += 1
                        last[gid] = fid
                TA._end_frame()
                if TA.centers is None: continue
                for raw, box, c, gid, gteam in rows:
                    if gteam in ('left', 'right'):
                        fid = RL.alias.get(raw, raw); lab = TA.team(fid)
                        cnt[(lab, gteam)] = cnt.get((lab, gteam), 0) + 1
            n = sum(cnt.values())
            best = max(sum(v for (lab, gt_), v in cnt.items() if mp.get(lab) == gt_) for mp in ({'team0': 'left', 'team1': 'right'}, {'team0': 'right', 'team1': 'left'}))
            tot[name][0] += best; tot[name][1] += idsw; tot[name][2] += n
    return {n: (round(100 * a / max(c, 1), 2), b, c) for n, (a, b, c) in tot.items()}
