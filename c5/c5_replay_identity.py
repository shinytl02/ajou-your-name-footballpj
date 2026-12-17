"""
저장된 추적 결과(frames.jsonl)와 영상(mp4)으로 이름 식별(identity)만 다시 돌리는 도구.

왜: 읽는 간격(WHO_EVERY)·확정 문턱(WHO_THR)·판독 문턱(WHO_LEG_TH) 같은 값을 바꿔 가며 비교하려면
    사람 검출·추적·공 검출까지 매번 다시 돌릴 필요가 없다. run_pipeline.py 가 identify() 에 넘긴 tracks 가
    frames.jsonl 의 tracks 와 똑같으므로 (같은 프레임 번호, 같은 박스), 그걸 그대로 다시 넣어 주면 결과가 같다.

속도: 모델 결과를 '크롭 이미지 내용' 기준으로 기억해 둔다(CachedModels).
      그래서 같은 크롭을 다시 읽는 설정(문턱·팀 바뀜·재확인 등)은 처음 한 번만 모델이 돌고 그다음은 거의 즉시 끝난다.
      읽는 간격이나 판독 문턱을 바꾸면 새 크롭만 모델에 들어간다.

공유 파일(identity/, run_pipeline.py)은 고치지 않는다.
"""
import os, sys, re, json, hashlib, time

ROOT = os.environ.get('WHO_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np


class CachedModels:
    """identity.models.Models 와 같은 모양(legibility, read)에, 크롭 내용으로 결과를 기억하는 겹싸개"""

    def __init__(self, base):
        self.base = base
        self.leg, self.rd = {}, {}
        self.n_leg_calls = self.n_read_calls = 0           # 실제로 모델에 들어간 크롭 수

    @staticmethod
    def _key(c):
        return hashlib.blake2b(np.ascontiguousarray(c).tobytes(), digest_size=12).digest()

    def legibility(self, crops):
        keys = [self._key(c) for c in crops]
        miss = [i for i, k in enumerate(keys) if k not in self.leg]
        if miss:
            out = self.base.legibility(np.stack([crops[i] for i in miss]))
            self.n_leg_calls += len(miss)
            for i, v in zip(miss, out):
                self.leg[keys[i]] = float(v)
        return np.array([self.leg[k] for k in keys], np.float32)

    def read(self, crops):
        keys = [self._key(c) for c in crops]
        miss = [i for i, k in enumerate(keys) if k not in self.rd]
        if miss:
            labs, confs = self.base.read(np.stack([crops[i] for i in miss]))
            self.n_read_calls += len(miss)
            for i, l, p in zip(miss, labs, confs):
                self.rd[keys[i]] = (l, float(p))
        return [self.rd[k][0] for k in keys], np.array([self.rd[k][1] for k in keys], np.float32)


def load_tracks(frames_jsonl):
    """{frame_num: [track dict, ...]} (프레임 번호 1부터, 와이드샷이 아니면 빈 목록)"""
    T = {}
    for line in open(frames_jsonl, encoding='utf-8'):
        r = json.loads(line)
        T[int(r['frame_num'])] = r.get('tracks', [])
    return T


def read_frames(mp4):
    """영상을 순서대로 읽어 (프레임 번호 1부터, BGR 이미지)"""
    import cv2
    cap = cv2.VideoCapture(mp4)
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        i += 1
        yield i, img
    cap.release()


def replay_one(tracks, mp4, roster, models, reid=None, app_every=1, **cfg):
    """한 시퀀스에 이름 식별을 다시 돌린다. cfg 는 identity.engine.Identifier 인자(thr, every, recheck, teamflip, leg_th, team_map, gallery, gal_tau ...).
    reid: c3_reid.ReIDEmbedder. 주면 app_every 프레임마다 트랙 박스의 외형 벡터를 뽑아 appearance 로 넘긴다 (외형 갤러리용).
          파이프라인(--reid-track)은 추적기가 뽑은 검출 박스 벡터를 넘기므로 숫자가 조금 다를 수 있다.
    반환: {프레임(int): [(x1, y1, x2, y2, 이름 or None, track_id), ...]}  (c5_eval_snmot.read_pred 와 같은 모양)"""
    from identity.engine import Identifier, Roster
    ident = Identifier(models, roster if isinstance(roster, Roster) else Roster.load(roster), **cfg)
    P = {}
    for fn, img in read_frames(mp4):
        if fn not in tracks:
            continue
        T = tracks[fn]
        app = None
        if reid is not None and T and fn % app_every == 0:
            E, ok = reid.embed(img, [(t['bbox'][0], t['bbox'][1], t['bbox'][2] - t['bbox'][0], t['bbox'][3] - t['bbox'][1]) for t in T])
            app = {t['track_id']: E[k] for k, t in enumerate(T) if ok[k]}
        out = ident(fn, T, img, app)            # run_pipeline 과 같이 모든 프레임에서 부른다 (빈 목록 포함)
        rows = []
        for t in T:
            d = out.get(t['track_id']) or {}
            nm = d.get('player_name') if d.get('identity_status') == 'confirmed' else None
            rows.append((*t['bbox'], nm, t['track_id']))
        P[fn] = rows
    return P


def replay_setting(tag, seqs, test_zip, work, out_root, models, cfg, from_tag, verbose=True):
    """from_tag 로 이미 돌려 둔 추적(out_root/from_tag/<seq>/frames.jsonl) 위에서 cfg 설정으로 이름만 다시 돌리고 점수를 낸다.
    결과는 out_root/replay_<tag>_per_seq.json 에 저장. 반환 {seq: score_seq 결과}"""
    from c5_eval_snmot import prepare_sequence, score_seq
    per = {}; t0 = time.time()
    for s in seqs:
        mp4, nm, gt, rj = prepare_sequence(s, test_zip, work)
        tr = load_tracks(f'{out_root}/{from_tag}/{s}/frames.jsonl')
        c = dict(cfg); bf = c.pop('backfill', None)           # 'all' = 전체, 정수 = 그 프레임 수만큼 앞까지, 없으면 안 함
        pred = replay_one(tr, mp4, rj, models, **c)
        if bf is not None:
            pred = backfill(pred, window=None if bf == 'all' else int(bf))
        per[s] = score_seq(gt, pred)
        if verbose:
            r = per[s]
            print(f'  {tag} {s}: 이름 {100*r["named"]/max(r["n"],1):5.1f}%  맞음 {100*r["correct"]/max(r["n"],1):5.1f}%  ({time.time()-t0:.0f}s)', flush=True)
    safe = re.sub(r'[^0-9A-Za-z가-힣._-]+', '_', tag)          # 설정 이름에 / 같은 글자가 있어도 파일 이름이 깨지지 않게
    json.dump(per, open(f'{out_root}/replay_{safe}_per_seq.json', 'w'))
    return per


def sweep(settings, seqs, test_zip, work, out_root, models, from_tag, base_tag=None):
    """settings: {태그: cfg dict}. 각 설정의 정확도·정밀도(구간 포함)와, base_tag 가 있으면 그 설정과의 짝비교를 출력"""
    from c5_eval_snmot import summarize, paired_diff
    res = {}
    for tag, cfg in settings.items():
        t0 = time.time()
        res[tag] = replay_setting(tag, seqs, test_zip, work, out_root, models, cfg, from_tag, verbose=False)
        tot, ci = summarize(res[tag])
        line = (f'{tag:28s} 정확도 {tot["acc"]:5.1f} [{ci["acc"][0]:4.1f},{ci["acc"][1]:4.1f}]  정밀도 {tot["prec"]:5.1f} [{ci["prec"][0]:4.1f},{ci["prec"][1]:4.1f}]'
                f'  이름뜸 {tot["cov"]:5.1f}  ({time.time()-t0:.0f}s)')
        if base_tag and base_tag in res and tag != base_tag:
            d, (lo, hi) = paired_diff(res[base_tag], res[tag], 'acc')
            dp, (plo, phi) = paired_diff(res[base_tag], res[tag], 'prec')
            line += f'   | 기준 대비 정확도 {d:+.1f} [{lo:+.1f},{hi:+.1f}] 정밀도 {dp:+.1f} [{plo:+.1f},{phi:+.1f}]'
        print(line, flush=True)
    return res


# ───────────────────────────────────────────── 백필(뒤늦게 이름 채우기): 모델 없이 저장된 결과만 씀
def backfill(pred, window=None, max_other=0.2):
    """한 번 이름이 확정된 트랙의 '이름 없는 프레임'에 그 이름을 채운다. pred = read_pred 결과 {frame: [(x1,y1,x2,y2,이름,track_id)]}.
    window: 처음 이름이 붙은 프레임보다 몇 프레임 앞까지 채울지 (None = 전부, 25 = 1초 …).
            실시간이 아니라 '지연 허용' 방식이다: 이름이 확정되기까지 기다렸다가 그 앞 구간에 표시한다 (영상 후처리 / 지연 표시용).
    max_other: 한 트랙에 다른 이름이 이 비율보다 많이 섞여 있으면(ID 전환 의심) 채우지 않는다.
    이미 이름이 있는 프레임은 건드리지 않는다."""
    from collections import Counter, defaultdict
    names, frames = defaultdict(Counter), defaultdict(list)
    for f in sorted(pred):
        for r in pred[f]:
            frames[r[5]].append(f)
            if r[4] is not None:
                names[r[5]][r[4]] += 1
    fill = {}
    for tid, c in names.items():
        main, k = c.most_common(1)[0]
        if (sum(c.values()) - k) / sum(c.values()) > max_other:
            continue
        first = min(f for f in frames[tid] if any(r[5] == tid and r[4] is not None for r in pred[f]))
        fill[tid] = (main, first - window if window is not None else -10**9)
    out = {}
    for f, rows in pred.items():
        new = []
        for r in rows:
            if r[4] is None and r[5] in fill and f >= fill[r[5]][1]:
                r = (*r[:4], fill[r[5]][0], r[5])
            new.append(r)
        out[f] = new
    return out


def eval_backfill(tag, seqs, test_zip, work, out_root, windows=(0, 25, 75, 250, None)):
    """out_root/tag/<seq>/ 에 저장된 실제 실행 결과에 백필을 적용해 점수를 낸다 (모델 안 돌림). windows=0 은 백필 없음(기준)"""
    from c5_eval_snmot import prepare_sequence, score_seq, read_pred, summarize, paired_diff
    res = {w: {} for w in windows}
    for s in seqs:
        mp4, nm, gt, rj = prepare_sequence(s, test_zip, work)
        P = read_pred(f'{out_root}/{tag}/{s}/frames.jsonl')
        for w in windows:
            res[w][s] = score_seq(gt, P if w == 0 else backfill(P, window=w if w != 0 else None))
    base = res[windows[0]]
    for w in windows:
        tot, ci = summarize(res[w])
        line = f'백필 창 {"없음" if w == 0 else ("전체" if w is None else str(w) + "프레임")}'.ljust(16) + f'정확도 {tot["acc"]:5.1f} [{ci["acc"][0]:4.1f},{ci["acc"][1]:4.1f}]  정밀도 {tot["prec"]:5.1f} [{ci["prec"][0]:4.1f},{ci["prec"][1]:4.1f}]  이름뜸 {tot["cov"]:5.1f}'
        if w != windows[0]:
            d, (lo, hi) = paired_diff(base, res[w], 'acc'); dp, (plo, phi) = paired_diff(base, res[w], 'prec')
            line += f'  | 정확도 {d:+.1f} [{lo:+.1f},{hi:+.1f}] 정밀도 {dp:+.1f} [{plo:+.1f},{phi:+.1f}]'
        print(line)
    return res


# ───────────────────────────────────────────── 선수 단위 정확도 (프레임 단위와 함께 보고)
def player_level(gt, pred, iou_th=0.5):
    """정답 선수(팀#번호) 한 명당 '짝지어진 프레임에서 가장 많이 붙은 이름'이 맞는지.
    반환 dict(players, named(이름이 한 번이라도 붙음), correct(가장 많이 붙은 이름이 맞음))"""
    from collections import Counter, defaultdict
    from scipy.optimize import linear_sum_assignment
    from c5_eval_snmot import iou_matrix
    votes = defaultdict(Counter); seen = set()
    for f, G in gt.items():
        P = pred.get(f, [])
        for g in G:
            seen.add(g[4])
        if not P:
            continue
        M = iou_matrix([g[:4] for g in G], [p[:4] for p in P])
        gi, pi = linear_sum_assignment(-M)
        for a, b in zip(gi, pi):
            if M[a, b] >= iou_th and P[b][4] is not None:
                votes[G[a][4]][P[b][4]] += 1
    named = [n for n in seen if votes[n]]
    return dict(players=len(seen), named=len(named), correct=sum(votes[n].most_common(1)[0][0] == n for n in named))


def eval_player_level(tag, seqs, test_zip, work, out_root):
    """실제 실행 결과(out_root/tag/<seq>/)로 선수 단위 정확도를 낸다 (모델 안 돌림)"""
    from c5_eval_snmot import prepare_sequence, read_pred
    tot = dict(players=0, named=0, correct=0)
    for s in seqs:
        mp4, nm, gt, rj = prepare_sequence(s, test_zip, work)
        r = player_level(gt, read_pred(f'{out_root}/{tag}/{s}/frames.jsonl'))
        for k in tot:
            tot[k] += r[k]
    print(f'선수 단위: 선수-시퀀스 {tot["players"]}명 중 이름이 붙은 선수 {tot["named"]} ({100*tot["named"]/tot["players"]:.1f}%), '
          f'가장 많이 붙은 이름이 맞음 {tot["correct"]} → 선수 단위 정확도 {100*tot["correct"]/tot["players"]:.1f}%, '
          f'정밀도 {100*tot["correct"]/max(tot["named"],1):.1f}%')
    return tot
