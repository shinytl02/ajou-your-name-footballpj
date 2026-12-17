"""
C4 공 소유자 판별 baseline (보고서 방식)
  - 발 위치 = 선수 bbox 아래쪽 중앙, 공 중심과의 거리 < α × bbox 높이 인 가장 가까운 track = 소유자
  - 후보가 없으면, 직전 소유자 track이 지금도 존재할 때만 최대 N프레임 유지
  - α, N 은 val에서 고르고 test에는 고정해서 적용
  - 평가: 라벨(선수/None) 프레임만. Ignore는 분모에서 제외.
          선수 프레임은 'GT↔예측 track 대응'으로 비교 (C3와 같은 IoU 대응)
"""
import math
from collections import defaultdict, Counter
import numpy as np
import c3_baseline as C


# ---------------------------------------------------------------- 입력 준비
def _primary_ball(boxes):
    """한 프레임에 공 GT가 여러 개면 선수 발에 가장 가까운 공을 경기구로 본다. (lab 버전과 무관하게 동작)"""
    balls = [b for b in boxes if b[1] == 'ball']
    if not balls:
        return None
    pls = [b for b in boxes if b[1] in ('player', 'goalkeeper')]
    if len(balls) == 1 or not pls:
        return balls[0]

    def ratio(b):
        bx, by, bw, bh = b[3]
        c = np.array([bx + bw / 2, by + bh / 2])
        return min(np.linalg.norm(c - np.array([x + w / 2, y + h])) / h for _, _, _, (x, y, w, h) in pls)
    return min(balls, key=ratio)


def ball_from_gt(lab, seq):
    """GT 공 중심 {frame: (cx, cy)}."""
    fr, _ = lab.gt(seq)
    out = {}
    for f, boxes in fr.items():
        b = _primary_ball(boxes)
        if b is not None:
            x, y, w, h = b[3]
            out[f] = (x + w / 2, y + h / 2)
    return out


def tracks_by_frame(pred_rows):
    d = defaultdict(list)
    for fr, tid, x, y, w, h in pred_rows:
        d[int(fr)].append((int(tid), x, y, w, h))
    return d


# ---------------------------------------------------------------- 소유자 판별
def possession_track(trk_by_frame, ball, n_frames, alpha, N):
    """프레임마다 소유자 track id (없으면 None). 반환 {frame: tid|None}"""
    out, last, last_f = {}, None, None
    for f in range(1, n_frames + 1):
        trk = trk_by_frame.get(f, [])
        b = ball.get(f)
        cand = None
        if b is not None and trk:
            best = None
            for tid, x, y, w, h in trk:
                if h <= 0:
                    continue
                r = math.hypot(b[0] - (x + w / 2), b[1] - (y + h)) / h
                if r < alpha and (best is None or r < best[0]):
                    best = (r, tid)
            if best:
                cand = best[1]
        if cand is not None:
            last, last_f = cand, f
            out[f] = cand
        elif last is not None and f - last_f <= N and any(t[0] == last for t in trk):
            out[f] = last          # 같은 track이 아직 있을 때만 유지
        else:
            out[f] = None
    return out


class PossessionStream:
    """possession_track()과 같은 규칙의 실시간 버전. alpha=0.8, N=0 (C2 gate 공 입력, val에서 선택)
    step(tracks=[(tid,x,y,w,h)...], ball=(cx,cy)|None) -> 소유자 track id | None"""

    def __init__(self, alpha=0.8, N=0):
        self.alpha, self.N = alpha, N; self.last = None; self.last_f = None; self.f = 0

    def step(self, tracks, ball):
        self.f += 1
        cand = None
        if ball is not None and tracks:
            best = None
            for tid, x, y, w, h in tracks:
                if h <= 0:
                    continue
                r = math.hypot(ball[0] - (x + w / 2), ball[1] - (y + h)) / h
                if r < self.alpha and (best is None or r < best[0]):
                    best = (r, tid)
            if best:
                cand = best[1]
        if cand is not None:
            self.last, self.last_f = cand, self.f
            return cand
        if self.last is not None and self.f - self.last_f <= self.N and any(t[0] == self.last for t in tracks):
            return self.last
        return None


# ---------------------------------------------------------------- 평가
def evaluate_possession(labels, poss, mapping):
    """
    labels: {seq: {frame: int|'None'|'Ignore'}}, poss: {seq: {frame: tid|None}}, mapping: {seq: {pred_tid: gt_tid}}
    """
    n = Counter(); ok = Counter(); err = Counter()
    for seq, fl in labels.items():
        for f, lab in fl.items():
            if lab == 'Ignore':
                continue
            p = poss[seq].get(f)
            if lab == 'None':
                n['none'] += 1
                if p is None:
                    ok['none'] += 1
                else:
                    err['none_but_predicted_player'] += 1
            else:
                n['player'] += 1
                if p is None:
                    err['player_but_predicted_none'] += 1
                elif mapping[seq].get(p) == lab:
                    ok['player'] += 1
                else:
                    err['player_but_other_player'] += 1
    tot, good = n['player'] + n['none'], ok['player'] + ok['none']
    pct = lambda a, b: round(100 * a / b, 2) if b else None
    return dict(acc=pct(good, tot), acc_player=pct(ok['player'], n['player']), acc_none=pct(ok['none'], n['none']),
                n_player=n['player'], n_none=n['none'], errors=dict(err))


# ---------------------------------------------------------------- 전체 실행
def prepare(lab, seq_dirs_by_name, out_root, tracker_name, seqs, ball_fn):
    """각 시퀀스: 예측 track, GT 대응, 공 위치를 미리 계산"""
    import os
    P = {}
    for seq in seqs:
        sd = seq_dirs_by_name[seq]
        si = C.read_seqinfo(sd)
        pred = C.read_mot_txt(os.path.join(out_root, tracker_name, 'data', si['name'] + '.txt'))
        gt, _ = C.read_gt(sd)
        P[seq] = dict(trk=tracks_by_frame(pred), mapping=C.match_tracks_to_gt(pred, gt),
                      ball=ball_fn(seq), n=si['seqLength'])
    return P


def run_all(P, labels, alpha, N):
    poss = {s: possession_track(P[s]['trk'], P[s]['ball'], P[s]['n'], alpha, N) for s in labels}
    return evaluate_possession(labels, poss, {s: P[s]['mapping'] for s in labels})


def grid_search(P, labels, alphas, Ns):
    rows = []
    for a in alphas:
        for N in Ns:
            r = run_all(P, labels, a, N)
            rows.append((r['acc'], -N, -a, a, N, r))
    rows.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)   # 정확도 높은 순, 동점이면 N 작은 것, α 작은 것
    best = rows[0]
    return dict(alpha=round(best[3], 3), N=best[4], val=best[5]), rows


def c4_baseline(lab, out_root, tracker_name, ball_fn=None,
                alphas=tuple(np.round(np.arange(0.2, 1.55, 0.1), 2)), Ns=(0, 2, 5, 10, 15, 25, 40), verbose=True):
    fl = lab.frame_labels()
    val = {s: v for s, v in fl['val'].items()}
    test = {s: v for s, v in fl['test'].items()}
    ball_fn = ball_fn or (lambda seq: ball_from_gt(lab, seq))
    P = prepare(lab, lab.dirs, out_root, tracker_name, sorted(set(val) | set(test)), ball_fn)
    best, rows = grid_search(P, val, alphas, Ns)
    res_test = run_all(P, test, best['alpha'], best['N'])
    res_n0 = run_all(P, test, best['alpha'], 0)       # 유지(N) 없이 (비교용)
    if verbose:
        print(f"[val 최적] α={best['alpha']}, N={best['N']} -> {best['val']}")
        print('[val 상위 5]'); [print(f"  α={t[3]:.2f} N={t[4]:>2}  acc={t[0]}") for t in rows[:5]]
        print(f"[test, 고정 α={best['alpha']} N={best['N']}] {res_test}")
        print(f"[test, N=0 (유지 없음)] {res_n0}")
    return dict(best=best, test=res_test, test_N0=res_n0, grid=[(t[3], t[4], t[0]) for t in rows])


# ---------------------------------------------------------------- 오류 구간 진단
def diagnose(lab, out_root, tracker_name, alpha, N, split='test', ball_fn=None):
    """틀린 프레임을 (시퀀스, 연속 구간, 정답, 예측 track→GT id)로 묶어서 보여준다."""
    labels = lab.frame_labels()[split]
    ball_fn = ball_fn or (lambda seq: ball_from_gt(lab, seq))
    P = prepare(lab, lab.dirs, out_root, tracker_name, sorted(labels), ball_fn)
    rows = []
    for seq, fl in labels.items():
        poss = possession_track(P[seq]['trk'], P[seq]['ball'], P[seq]['n'], alpha, N)
        cur = None
        for f in sorted(fl):
            lab_f = fl[f]
            if lab_f == 'Ignore':
                continue
            p = poss.get(f)
            pg = P[seq]['mapping'].get(p) if p is not None else None
            ok = (p is None) if lab_f == 'None' else (p is not None and pg == lab_f)
            if ok:
                cur = None
                continue
            key = (seq, lab_f, p, pg)
            if cur and cur[0] == key and f == cur[2] + 1:
                cur[2] = f
            else:
                cur = [key, f, f]; rows.append(cur)
    for (seq, lab_f, p, pg), a, b in rows:
        print(f'{seq} {a}~{b}: 정답={lab_f}, 예측 track={p} (GT id로는 {pg})')
    return rows


# ---------------------------------------------------------------- C2(공 검출) 예측으로 돌리기
def detect_balls(model, lab, imgsz=1280, ball_cls=None, margin=40, min_conf=0.05, batch=16, verbose=True):
    """
    라벨 구간(앞쪽 margin프레임 포함)의 프레임에서 공을 검출. 프레임마다 conf 가장 높은 공 1개만 저장.
    반환 {seq: {frame: (cx, cy, conf)}}
    """
    import os
    names = getattr(model, 'names', None) or {}
    if ball_cls is None:
        hit = [k for k, v in names.items() if str(v).lower() == 'ball']
        ball_cls = hit[0] if hit else (0 if len(names) <= 1 else 1)
    if verbose:
        print('공 클래스 id:', ball_cls, '| 모델 클래스:', names)
    rows = lab.rows
    need = defaultdict(set)
    for r in rows:
        si = C.read_seqinfo(lab.dirs[r['seq']])
        for f in range(max(1, r['start'] - margin), min(si['seqLength'], r['end']) + 1):
            need[r['seq']].add(f)
    out = {}
    for seq, frames in need.items():
        sd = lab.dirs[seq]; si = C.read_seqinfo(sd)
        fl = sorted(frames)
        paths = [os.path.join(sd, si['imDir'], f'{f:06d}{si["imExt"]}') for f in fl]
        det = {}
        for i in range(0, len(paths), batch):
            res = model.predict(paths[i:i + batch], imgsz=imgsz, conf=min_conf, verbose=False)
            for f, r in zip(fl[i:i + batch], res):
                b = r.boxes
                if b is None or len(b) == 0:
                    continue
                xyxy = b.xyxy.cpu().numpy(); conf = b.conf.cpu().numpy(); cls = b.cls.cpu().numpy()
                idx = [j for j in range(len(cls)) if int(cls[j]) == int(ball_cls)]
                if not idx:
                    continue
                j = max(idx, key=lambda k: conf[k])
                x1, y1, x2, y2 = xyxy[j]
                det[f] = (float((x1 + x2) / 2), float((y1 + y2) / 2), float(conf[j]))   # numpy -> 순수 float (JSON 저장용)
        out[seq] = det
        if verbose:
            print(f'  {seq}: {len(fl)}프레임 중 {len(det)}프레임에서 공 검출')
    return out


def ball_fn_from_cache(cache, min_conf=0.25):
    return lambda seq: {f: (c[0], c[1]) for f, c in cache.get(seq, {}).items() if c[2] >= min_conf}


def ball_recall(lab, cache, min_conf=0.25, hit_px=15):
    """라벨된(Ignore 제외) 프레임 중 GT 공이 있는 프레임에서: 검출률, 위치가 맞은 비율(중심 거리 hit_px 이하)"""
    fl = lab.frame_labels(); n = det = hit = 0
    for sp in ('val', 'test'):
        for seq, frames in fl[sp].items():
            gtb = ball_from_gt(lab, seq)
            for f, l in frames.items():
                if l == 'Ignore' or f not in gtb:
                    continue
                n += 1
                c = cache.get(seq, {}).get(f)
                if c and c[2] >= min_conf:
                    det += 1
                    if math.hypot(c[0] - gtb[f][0], c[1] - gtb[f][1]) <= hit_px:
                        hit += 1
    return dict(frames=n, detected=round(100 * det / max(n, 1), 1), hit=round(100 * hit / max(n, 1), 1))
