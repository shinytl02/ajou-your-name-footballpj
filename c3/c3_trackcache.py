"""
C3 검출 캐시 → BoT-SORT · 재연결 · 외형 되돌리기를 CPU로 빠르게 다시 돌리기 (2026-11-11)

왜
  11/9 설정 탐색은 설정 하나마다 검출기를 다시 돌려서 14개에 7~8분, 35개에 20분이 걸렸다.
  검출 결과·외형 벡터·카메라 움직임(GMC)을 한 번만 저장해 두면 추적 설정 실험은 CPU로 1~2분이면 된다.
  그리고 새로 시험할 것 두 가지:
   (L) 낮은 conf 검출로 기존 트랙 잇기: 지금은 검출 단계에서 conf 0.25 미만을 버려서
       BoT-SORT의 2차 매칭(track_low_thresh 0.1 ~ track_high_thresh 0.25 구간, ByteTrack의 핵심)이 한 번도 안 돈다.
       conf_in=0.1로 넣으면 가려져서 conf가 떨어진 선수를 기존 트랙에 이어 붙인다. 새 트랙은 여전히 0.7 이상만 만든다.
   (R) 우리가 학습한 외형 임베딩(reid_r18_v2)을 BoT-SORT 매칭 자체에 쓰기 (with_reid). 예전 'ReID 켜도 노이즈 수준'은
       기본 모델로 잰 것이고, 지금 외형 벡터는 '겹친 뒤 되돌리기'에만 쓰고 있다.
   (G) 재연결에 외형 조건: 새 트랙의 외형이 끊긴 트랙과 너무 다르면(cos < app_tau) 이어붙이지 않음.
       (예전에 넣었다 뺀 건 '팀 색' 조건이었고, 이건 학습한 임베딩)

결과 (2026-11-11, c3_eval_trackcache.py)
  재현: TUNE 14개 최종 HOTA 이 코드 62.99 vs 11/9 model.track 63.03 (단계마다 차이 0.1 이내)
  TUNE에서 단계별 선택(0.1 넘게 올라야 채택): L 안 됨(-0.5~+0.1), R 채택(appearance 0.25, proximity 0.7), B 안 됨(0.0), G 채택(app_tau 0.2)
  EVAL 35개 (한 번만 봄), 최종 단계:
     기준(이 코드)              HOTA 64.61  DetA 73.88  AssA 56.60  IDF1 75.53  IDSW 1278   (11/9 기록 64.83 / 75.81)
     + R 외형으로 매칭          HOTA 65.50  AssA 58.05  IDF1 76.39
     + G 재연결 외형 조건       HOTA 66.36  DetA 74.02  AssA 59.59  IDF1 77.44  IDSW 1530   (기준 대비 +1.75 / +1.90)
  단계별(새 설정): BoT-SORT만 62.71→64.77, +재연결 63.68→66.12, +외형 되돌리기 64.61→66.36
  2차 조정 (TUNE에서 다시 고름, EVAL은 두 번째로 봄):
     track: conf_in 0.1, track_high_thresh 0.6, with_reid, appearance 0.25, proximity 0.8 / post: app_tau 0.25, 재연결 T=120
     EVAL 35개 최종  HOTA 67.66  DetA 74.50  AssA 61.54  IDF1 79.60  IDSW 941   (기준 대비 +3.05 / +4.06, IDSW -26%)
     단계별: BoT-SORT만 62.71→65.91, +재연결 63.68→67.50, 최종 64.61→67.66
     핵심: conf 0.6 미만 검출을 2차 매칭(IoU만)으로만 쓰게 하자 애매한 검출이 다른 선수의 트랙을 빼앗는 일이 줄었다.
           (1차 때 conf_in 0.1만으로는 효과가 없었고, 외형 매칭과 같이 써야 효과가 났다.)
     외형 되돌리기는 TUNE에서 끄면 -0.76이라 남김 (EVAL 참고값: 끄면 67.50)
  3차 (속도용, 11/13): conf 0.6 미만 검출(2차 매칭)에는 외형 벡터를 안 줌 = track(embed_low=False) + post(emb_min_conf=0.6) = 파이프라인 --reid-skip-low
     TUNE 67.54→67.70, EVAL 35개 최종  HOTA 67.84  DetA 74.53  AssA 61.84  IDF1 79.96  IDSW 1009  (기준 64.61 / 75.53 / 1278 대비 +3.23 / +4.43)
     속도(처음 보는 경기 1500프레임, 같은 회차): 예전 42.7ms(23.4 FPS) → --reid-track 45.7ms(21.9) → + skip-low 43.9ms(22.8)
     → 파이프라인 기본값: --reid-weights 를 주면 --reid-track + skip-low
  1차 주의: IDSW는 늘었다(1278→1530). 잘못 붙은 번호를 나중에 바로잡을 때도 '바뀜'으로 세기 때문으로 보이며, HOTA·IDF1은 모두 올랐다.
       새 설정은 모든 검출에 매 프레임 외형 벡터가 필요하다(지금 파이프라인은 2프레임마다, 추적 결과 박스에만) → 속도 확인 필요.

구성
  build_cache(...)  : GPU. 시퀀스마다 <out_dir>/<seq>.npz = dets[N,6](frame,x1,y1,x2,y2,conf) / emb[N,512] f16 / ok[N] / warp[T+1,2,3]
  SeqCache(path)    : npz 읽기
  track(cache, ...) : CPU. ultralytics BOTSORT(8.3.100) 그대로, 검출·GMC·외형만 캐시에서 넣음
                      → rows (frame, id, x, y, w, h, score, 캐시 행 번호)
  post(rows, cache) : 11/9 노트북 post_one과 같은 순서(재연결 → 외형 되돌리기), 외형 벡터만 캐시에서
                      → (재연결까지 rows, 최종 rows)

재현성: 원래 방식(model.track)과 다른 점
  - 외형 되돌리기에 쓰는 벡터: 원래는 추적기 출력 박스(칼만)로 자른 크롭, 여기서는 매칭된 검출 박스 크롭
  - 검출이 하나도 없는 프레임: 원래는 GMC를 건너뛰고 다음 프레임에서 두 프레임 사이 움직임을 계산, 여기서는 프레임별 움직임을 합성
  → 숫자가 조금 다를 수 있으므로 비교는 항상 이 코드로 만든 기준(conf_in 0.25, reid 끔)과 한다.
"""
import os, re, time, zipfile, math
from types import SimpleNamespace
import numpy as np

EYE23 = np.array([[1, 0, 0], [0, 1, 0]], np.float32)


# ---------------------------------------------------------------------------------------------
# 1. 캐시 만들기 (GPU)
# ---------------------------------------------------------------------------------------------
def _zip_frames(zf):
    """{seq: [(frame, member name), ...]}  (img1 아래 jpg)"""
    out = {}
    for n in zf.namelist():
        m = re.search(r'(SNMOT-\d+)/img1/(\d+)\.jpg$', n)
        if m:
            out.setdefault(m.group(1), []).append((int(m.group(2)), n))
    return {s: sorted(v) for s, v in out.items()}


def build_cache(test_zip, seqs, person_w, reid_w, out_dir, conf=0.1, imgsz=1280, batch=8, person_cls=0, log=print):
    import cv2
    from ultralytics import RTDETR
    from ultralytics.trackers.utils.gmc import GMC
    from c3_reid import ReIDEmbedder
    os.makedirs(out_dir, exist_ok=True)
    model = RTDETR(person_w); reid = ReIDEmbedder(reid_w)
    zf = zipfile.ZipFile(test_zip); frames = _zip_frames(zf)
    t_all = time.time()
    for k, seq in enumerate(seqs):
        dst = f'{out_dir}/{seq}.npz'
        if os.path.exists(dst):
            log(f'[{k + 1}/{len(seqs)}] {seq} 이미 있음'); continue
        t0 = time.time(); fl = frames[seq]; T = fl[-1][0]
        gmc = GMC(method='sparseOptFlow'); warp = np.tile(EYE23, (T + 1, 1, 1))
        D, E, OK = [], [], []
        for i in range(0, len(fl), batch):
            chunk = fl[i:i + batch]
            imgs = [cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR) for _, n in chunk]
            res = model.predict(imgs, conf=conf, imgsz=imgsz, classes=[person_cls], verbose=False)
            for (f, _), img, r in zip(chunk, imgs, res):
                warp[f] = gmc.apply(img)
                xyxy = r.boxes.xyxy.cpu().numpy().astype(np.float32); c = r.boxes.conf.cpu().numpy().astype(np.float32)
                if len(c):
                    e, ok = reid.embed(img, [(b[0], b[1], b[2] - b[0], b[3] - b[1]) for b in xyxy])
                    D.append(np.c_[np.full(len(c), f, np.float32), xyxy, c]); E.append(e.astype(np.float16)); OK.append(ok)
        D = np.concatenate(D) if D else np.zeros((0, 6), np.float32)
        E = np.concatenate(E) if E else np.zeros((0, 512), np.float16)
        OK = np.concatenate(OK) if OK else np.zeros(0, bool)
        tmp = dst[:-4] + '_tmp.npz'
        np.savez(tmp, dets=D, emb=E, ok=OK, warp=warp, T=T)
        os.replace(tmp, dst)
        log(f'[{k + 1}/{len(seqs)}] {seq} 검출 {len(D)}개 ({len(D) / T:.1f}/프레임) {time.time() - t0:.0f}초 | 누적 {(time.time() - t_all) / 60:.1f}분')


# ---------------------------------------------------------------------------------------------
# 2. 캐시 읽기
# ---------------------------------------------------------------------------------------------
class SeqCache:
    def __init__(self, path):
        z = np.load(path)
        self.dets = z['dets']; self.ok = z['ok']; self.warp = z['warp']; self.T = int(z['T'])
        e = z['emb'].astype(np.float32)
        n = np.linalg.norm(e, axis=1, keepdims=True)
        e = np.where(n > 0, e / np.maximum(n, 1e-12), 0)
        bad = ~self.ok | (n[:, 0] == 0)                     # 크롭이 너무 작아 벡터가 없는 검출: 아무것과도 안 닮은 벡터
        if bad.any():
            idx = np.where(bad)[0]; e[idx] = 0; e[idx, idx % e.shape[1]] = 1
        self.emb = e
        f = self.dets[:, 0].astype(int)
        order = np.argsort(f, kind='stable')
        self.rows_of = {}
        if len(f):
            uf, start = np.unique(f[order], return_index=True)
            for a, b, fr in zip(start, list(start[1:]) + [len(order)], uf):
                self.rows_of[int(fr)] = order[a:b]


def _compose(A, B):
    """A 다음 B 를 적용하는 2x3 아핀 변환"""
    R = B[:, :2] @ A[:, :2]; t = B[:, :2] @ A[:, 2] + B[:, 2]
    return np.c_[R, t].astype(np.float32)


# ---------------------------------------------------------------------------------------------
# 3. BoT-SORT 다시 돌리기 (CPU)
# ---------------------------------------------------------------------------------------------
BOT_DEFAULT = dict(tracker_type='botsort', track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.7,
                   track_buffer=30, match_thresh=0.7, fuse_score=True, gmc_method='sparseOptFlow',
                   proximity_thresh=0.5, appearance_thresh=0.25, with_reid=False, model='auto')


class _Enc:
    def __init__(self, st): self.st = st
    def inference(self, img, dets):                         # dets 마지막 열 = 이번 프레임 검출 안 번호
        if self.st['skip_below'] is not None:               # 2차 매칭용 낮은 conf 검출: 외형을 매칭에 안 쓰므로 벡터를 안 뽑음 (속도)
            return [None if self.st['C'][int(i)] < self.st['skip_below'] else self.st['E'][int(i)].copy() for i in dets[:, -1]]
        return [self.st['E'][int(i)].copy() for i in dets[:, -1]]


def track(cache, conf_in=0.25, embed_low=True, **kw):
    """conf_in: 추적기에 넣는 검출의 최소 conf (원래 파이프라인 = 0.25 = predict의 conf).
    embed_low: False면 track_high_thresh 미만 검출(2차 매칭, IoU만 씀)에는 외형 벡터를 안 줌 → 그 검출로 갱신된 트랙은 외형 평균을 안 바꿈.
    kw: BoT-SORT 설정 (BOT_DEFAULT 덮어쓰기). with_reid=True면 캐시의 외형 벡터로 매칭."""
    from ultralytics.trackers.bot_sort import BOTSORT
    args = SimpleNamespace(**{**BOT_DEFAULT, **kw})
    tr = BOTSORT(args, frame_rate=30); tr.reset()
    st = {'H': EYE23, 'E': None, 'C': None, 'skip_below': None if embed_low else args.track_high_thresh}
    tr.gmc.apply = lambda img, dets=None: st['H']
    if args.with_reid:
        tr.encoder = _Enc(st)
    dummy = np.zeros((1, 1, 3), np.uint8)
    pending = EYE23; out = []
    for f in range(1, cache.T + 1):
        pending = _compose(pending, cache.warp[f])
        idx = cache.rows_of.get(f)
        if idx is None:
            continue
        sel = idx[cache.dets[idx, 5] >= conf_in]
        if len(sel) == 0:                                   # 원래도 검출이 없으면 추적기를 안 부름
            continue
        st['H'] = pending; pending = EYE23
        d = cache.dets[sel]
        xywh = np.c_[(d[:, 1] + d[:, 3]) / 2, (d[:, 2] + d[:, 4]) / 2, d[:, 3] - d[:, 1], d[:, 4] - d[:, 2]].astype(np.float32)
        st['E'] = cache.emb[sel]; st['C'] = cache.dets[sel, 5]
        res = SimpleNamespace(conf=d[:, 5].astype(np.float32), xywh=xywh, cls=np.zeros(len(sel), np.float32))
        for o in tr.update(res, dummy):
            x1, y1, x2, y2, tid, sc = (float(v) for v in o[:6])
            out.append((f, int(tid), x1, y1, x2 - x1, y2 - y1, sc, int(sel[int(o[7])])))
    return out


# ---------------------------------------------------------------------------------------------
# 4. 재연결 → 외형 되돌리기 (11/9 노트북 post_one과 같은 순서)
# ---------------------------------------------------------------------------------------------
class _CachedEmbedder:
    def __init__(self): self.E = None; self.ok = None
    def embed(self, img, boxes): return self.E, self.ok


def window_relink(rows, cache, has, L=10, T=120, a=1.0, mg=15, vel_win=5, app_w=1.0, tau=0.25, app_k=30):
    """궤적 단위 재연결 (C2 궤적 방식을 C3 에 옮김, 2026-11-15 실험)
    지금 재연결(c3_relink.Relinker)은 새 트랙이 처음 보인 프레임에서, 먼저 온 순서대로 하나씩 끊긴 트랙에 붙인다.
    여기서는 새 트랙의 처음 L프레임을 지켜본 뒤(= 화면 표시 L프레임 지연) 결정하고, 같은 프레임에 결정할 새 트랙들은
    끊긴 트랙들과 한꺼번에 헝가리안으로 짝짓는다.
      비용 = 위치(끊긴 트랙 끝 + 속도 외삽 vs 새 트랙 시작, 키 × (a + 0.05·gap) 로 나눔, 1 넘으면 불가)
           + app_w × (1 − 코사인(끊긴 트랙 최근 외형 평균, 새 트랙 처음 L프레임 외형 평균)), 코사인 < tau 면 불가
      끊긴 트랙 후보: 그 번호가 새 트랙 시작 전에 끝났고(동시에 살아 있으면 다른 선수), 끊긴 지 T프레임 이내
    반환 {원래 트랙 번호: 최종 번호}
    결과 (11/15, c3_eval_trackcache 셀 9, TUNE 14, 지금 기본 67.70 대비): L 10 · tau 0.25 · app_w 0.5 가 최고 67.79 (+0.10),
      L 0 은 −0.02~−0.74, L 25 는 −0.02~−0.28, tau 0.4 는 모두 손해 → 채택 기준(+0.1 초과) 미달로 기각, EVAL 안 봄.
      재연결 단계는 이미 위치 + 외형 조건으로 충분해서, 결정을 늦추고 한꺼번에 짝지어도 더 얻을 게 거의 없다."""
    from scipy.optimize import linear_sum_assignment
    seg = {}
    for r in rows:
        seg.setdefault(r[1], []).append((r[0], r[2] + r[4] / 2, r[3] + r[5] / 2, r[5], r[7]))
    for k in seg:
        seg[k].sort()
    span = {k: (v[0][0], v[-1][0]) for k, v in seg.items()}
    def app_mean(obs):
        E = [cache.emb[o[4]] for o in obs if has(o[4])]
        if not E:
            return None
        m = np.mean(E, 0); n = np.linalg.norm(m)
        return m / n if n > 0 else None
    fid_of, state = {}, {}                                  # state[최종 번호] = 마지막 프레임, 최근 관측들
    order = sorted(seg, key=lambda k: (min(span[k][0] + L, span[k][1]), span[k][0]))
    i = 0
    while i < len(order):
        d = min(span[order[i]][0] + L, span[order[i]][1]); batch = []
        while i < len(order) and min(span[order[i]][0] + L, span[order[i]][1]) == d:
            batch.append(order[i]); i += 1
        cands = [f for f, st in state.items()]
        C = np.full((len(batch), len(cands)), 1e6)
        for bi, r in enumerate(batch):
            s0 = span[r][0]; f0, cx, cy, h0, _ = seg[r][0]
            ea = app_mean([o for o in seg[r] if o[0] <= d])
            for ci, f in enumerate(cands):
                st = state[f]; gap = s0 - st['last']
                if gap < 1 or gap > T:
                    continue
                hist = st['obs'][-vel_win:]
                if len(hist) >= 2 and hist[-1][0] > hist[0][0]:
                    df = hist[-1][0] - hist[0][0]; v = ((hist[-1][1] - hist[0][1]) / df, (hist[-1][2] - hist[0][2]) / df)
                else:
                    v = (0.0, 0.0)
                g = min(gap, mg); px, py = hist[-1][1] + v[0] * g, hist[-1][2] + v[1] * g
                rad = hist[-1][3] * (a + 0.05 * gap)
                dpos = math.hypot(cx - px, cy - py) / rad if rad > 0 else 9.0
                if dpos > 1.0:
                    continue
                eb = st['app']
                if ea is not None and eb is not None:
                    c = float(ea @ eb)
                    if c < tau:
                        continue
                    C[bi, ci] = dpos + app_w * (1 - c)
                else:
                    C[bi, ci] = dpos + app_w * 0.5
        assign = {}
        if cands and batch:
            ri, ci = linear_sum_assignment(C)
            assign = {batch[x]: cands[y] for x, y in zip(ri, ci) if C[x, y] < 1e5}
        for r in batch:
            f = assign.get(r, r); fid_of[r] = f
            st = state.setdefault(f, dict(last=-1, obs=[], app=None))
            st['last'] = span[r][1]; st['obs'] = (st['obs'] + seg[r])[-max(vel_win, app_k):]
            m = app_mean(st['obs'][-app_k:])
            st['app'] = m if m is not None else st['app']
    return fid_of


def post(rows, cache, relink_kw=None, swap_kw=None, app_tau=None, app_alpha=0.9, swap=True, emb_min_conf=None, window=None):
    """rows: track() 출력. app_tau: 재연결 외형 조건 (None=끔). 반환 (재연결까지, 최종) 같은 형식 rows (frame, id, x, y, w, h, score, 캐시 행 번호)
    emb_min_conf: 주면 conf가 이보다 낮은 검출로 나온 행은 외형 벡터가 없는 것으로 봄 (track(embed_low=False)와 짝, 파이프라인 --reid-skip-low와 같음)
    window: dict 를 주면 Relinker 대신 window_relink(궤적 단위 재연결, 그 dict 가 인자)를 쓴다. relink_kw · app_tau 는 무시"""
    has = (lambda g: bool(cache.ok[g])) if emb_min_conf is None else (lambda g: bool(cache.ok[g]) and cache.dets[g, 5] >= emb_min_conf)
    from c3_relink import Relinker
    from c3_reid import AppearanceSwapper
    by_f = {}
    for r in rows:
        by_f.setdefault(r[0], []).append(r)
    rl = Relinker(**(relink_kw or {}))
    emb = _CachedEmbedder(); sw = AppearanceSwapper(emb, **(swap_kw or {})) if swap else None
    mem = {}
    wmap = window_relink(rows, cache, has, **window) if window is not None else None
    out_rl, out_fin = [], []
    for f in range(1, cache.T + 1):
        rs = by_f.get(f, [])
        rl.begin_frame([r[1] for r in rs])
        fids = []
        for r in (rs if wmap is None else ()):
            ok = None
            if app_tau is not None and r[1] not in rl.seen and has(r[7]):
                e = cache.emb[r[7]]
                ok = lambda fid, e=e: fid not in mem or float(mem[fid] @ e) >= app_tau
            fids.append(rl.update(f, r[1], *r[2:6], ok=ok))
        if wmap is not None:
            fids = [wmap[r[1]] for r in rs]
        if app_tau is not None and wmap is None:
            for fid, r in zip(fids, rs):
                if has(r[7]):
                    m = mem.get(fid); e = cache.emb[r[7]]
                    m = e if m is None else app_alpha * m + (1 - app_alpha) * e
                    mem[fid] = m / max(np.linalg.norm(m), 1e-12)
        if sw is not None:
            g = [r[7] for r in rs]
            emb.E = cache.emb[g] if rs else np.zeros((0, 512), np.float32); emb.ok = np.array([has(x) for x in g], bool)
            fin = sw.step(f, True if rs else None, [(fid, *r[2:6]) for fid, r in zip(fids, rs)])
        else:
            fin = fids
        for fid, gid, r in zip(fids, fin, rs):
            out_rl.append((f, fid, *r[2:8])); out_fin.append((f, gid, *r[2:8]))           # 마지막 = 캐시 행 번호 (smooth_tracks 용)
    return out_rl, out_fin


def write_mot(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        for r in rows:
            f.write(f'{int(r[0])},{int(r[1])},{r[2]:.6f},{r[3]:.6f},{r[4]:.6f},{r[5]:.6f},{r[6]:.4f},-1,-1,-1\n')
