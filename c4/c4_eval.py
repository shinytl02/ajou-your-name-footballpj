"""
c4_eval — C4 공 소유자 판별 평가 (SoccerNet-GSR · 사람 라벨)

규약은 docs/c4-protocol.md. 이 파일은 그 규약을 그대로 코드로 옮긴 것이다.

사다리 — 한 단계에 한 부품씩만 예측으로 바꾼다
  R0  GT 선수 박스 + GT 공          거리 규칙 자체의 상한
  R1  예측 선수(C1+C3) + GT 공      선수 검출·추적이 깎는 양  = R0 − R1
  R2  예측 선수 + 예측 공(C2)       실제 운용 성능.  공 검출이 깎는 양 = R1 − R2
  R2* run_pipeline 이 기록한 owner_track_id 그대로 (α=0.8, N=0 운용값 확인용)

예측 입력은 `run_pipeline.py` 를 **수정 없이** 돌린 출력(frames.jsonl)이다. 시퀀스마다
<pred>/<SNGS-xxx>/frames.jsonl. 와이드샷이 아닌 프레임은 파이프라인이 선수를 내보내지
않으므로 소유자도 없다 — 그것까지 운용 성능에 포함된다.

채점 — 프레임마다 예측 박스와 GT 박스를 IoU≥0.5 로 짝짓고, '소유자 박스가 그 프레임에서
정답 선수의 박스와 짝지어졌는가'를 본다. ID 가 시퀀스 내내 일관적인지는 C3 의 몫이라
여기서는 보지 않는다 (track 단위 대응 점수도 참고로 같이 낸다).

쓰는 법
  # 지금 바로 (모델 불필요) — R0 만
  python c4/c4_eval.py --data <gamestate-2025> --labels c4/labels_v1.csv --gt-only
  # 파이프라인을 돌린 뒤
  python c4/c4_eval.py --data <gamestate-2025> --labels c4/labels_v1.csv --pred <frames 폴더> --out c4_report.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
for d in ('c3', 'c4'):
    p = os.path.join(os.path.dirname(HERE), d)
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np                                    # noqa: E402
import c4_gsr as G                                    # noqa: E402
from c4_baseline import possession_track, _primary_ball   # noqa: E402  같은 규칙을 그대로 쓴다

ALPHAS = tuple(round(a, 2) for a in np.arange(0.2, 1.55, 0.1))
NS = (0, 2, 5, 10, 15, 25, 40)


# ───────────────────────────────────────────────────────────── 입력
def load_labels(path):
    """-> rows, {split: {seq: {frame: label}}}  label = int | 'None' | 'Ignore'"""
    rows = []
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            r['start'], r['end'] = int(r['start']), int(r['end'])
            rows.append(r)
    fl = {'val': defaultdict(dict), 'test': defaultdict(dict)}
    for r in rows:
        lab = r['label'] if r['label'] in ('None', 'Ignore') else int(r['label'])
        for f in range(r['start'], r['end'] + 1):
            fl[r['split']][r['seq']][f] = lab
    seqs = {s for sp in fl.values() for s in sp}
    both = {s for s in fl['val']} & {s for s in fl['test']}
    if both:
        sys.exit(f'val/test 시퀀스가 겹친다: {sorted(both)}')
    return rows, fl, seqs


def find_seq_dirs(data_root, names):
    out = {}
    for split in sorted(os.listdir(data_root)):
        base = os.path.join(data_root, split)
        if not os.path.isdir(base):
            continue
        for n in names:
            sd = os.path.join(base, n)
            if n not in out and os.path.isfile(os.path.join(sd, 'Labels-GameState.json')):
                out[n] = sd
    miss = sorted(set(names) - set(out))
    if miss:
        sys.exit(f'GSR 시퀀스를 못 찾음: {miss}  (--data 경로 확인)')
    return out


def load_gt(sd):
    """-> n_frames, players {f: [(tid,x,y,w,h)]}, ball {f: (cx,cy)}"""
    si = G.read_seqinfo(sd)
    arr, info = G.read_gt(sd, keep_roles=('player', 'goalkeeper', 'ball'))
    boxes = defaultdict(list)
    for f, tid, x, y, w, h in arr:
        m = info[int(tid)]
        boxes[int(f)].append((int(tid), m['role'], m['team'], (x, y, w, h)))
    players, ball = {}, {}
    for f, bs in boxes.items():
        players[f] = [(t, *xywh) for t, role, _, xywh in bs if role in ('player', 'goalkeeper')]
        b = _primary_ball(bs)
        if b is not None:
            x, y, w, h = b[3]
            ball[f] = (x + w / 2, y + h / 2)
    return si['seqLength'], players, ball


def load_pred(path):
    """frames.jsonl -> players {f: [(tid,x,y,w,h)]}, ball {f:(cx,cy)}, owner {f: tid|None}, wide {f: bool}"""
    players, ball, owner, wide = {}, {}, {}, {}
    with open(path, encoding='utf-8') as fj:
        for line in fj:
            r = json.loads(line)
            f = int(r['frame_num'])
            players[f] = [(int(t['track_id']), t['bbox'][0], t['bbox'][1],
                           t['bbox'][2] - t['bbox'][0], t['bbox'][3] - t['bbox'][1]) for t in r['tracks']]
            b = r.get('ball')
            if b:
                ball[f] = (b['cx'], b['cy'])
                owner[f] = b.get('owner_track_id')
            else:
                owner[f] = None
            wide[f] = r.get('shot', 'wide') == 'wide'
    return players, ball, owner, wide


# ───────────────────────────────────────────────────────────── 대응
def match_frame(pred, gt, thr=0.5):
    """한 프레임 안에서 예측 박스 → GT id. IoU 큰 쌍부터 한 번씩 (탐욕)."""
    pairs = sorted(((G.iou_xywh(p[1:5], g[1:5]), p[0], g[0]) for p in pred for g in gt), reverse=True)
    m, used_p, used_g = {}, set(), set()
    for v, pt, gtid in pairs:
        if v < thr:
            break
        if pt in used_p or gtid in used_g:
            continue
        used_p.add(pt); used_g.add(gtid); m[pt] = gtid
    return m


def track_mapping(pred_players, gt_players):
    """시퀀스 전체 다수결로 예측 track → GT id (c3_baseline.match_tracks_to_gt 와 같은 정의)."""
    cnt = defaultdict(Counter)
    for f, ps in pred_players.items():
        for pt, gtid in match_frame(ps, gt_players.get(f, [])).items():
            cnt[pt][gtid] += 1
    return {p: c.most_common(1)[0][0] for p, c in cnt.items()}


# ───────────────────────────────────────────────────────────── 채점
def score(labels_by_seq, owner_gt_by_seq):
    """labels: {seq:{f:lab}}, owner_gt: {seq:{f: gt_id | None | 'unmatched'}} -> 프레임별 결과 목록과 요약"""
    per = []          # (seq, f, kind, ok)
    for seq, fl in labels_by_seq.items():
        og = owner_gt_by_seq[seq]
        for f, lab in fl.items():
            if lab == 'Ignore':
                continue
            p = og.get(f)
            if lab == 'None':
                per.append((seq, f, 'none', p is None, None if p is None else 'none_but_predicted_player'))
            else:
                if p is None:
                    per.append((seq, f, 'player', False, 'player_but_predicted_none'))
                elif p == lab:
                    per.append((seq, f, 'player', True, None))
                else:
                    per.append((seq, f, 'player', False, 'player_but_other_player'))
    return per


def summarize(per):
    n = Counter(k for _, _, k, _, _ in per)
    ok = Counter(k for _, _, k, o, _ in per if o)
    err = Counter(e for *_, e in per if e)
    pct = lambda a, b: 100 * a / b if b else float('nan')
    acc_p, acc_n = pct(ok['player'], n['player']), pct(ok['none'], n['none'])
    return dict(acc=pct(ok['player'] + ok['none'], n['player'] + n['none']),
                acc_player=acc_p, acc_none=acc_n,
                balanced=(acc_p + acc_n) / 2 if n['player'] and n['none'] else float('nan'),
                n_player=n['player'], n_none=n['none'], errors=dict(err))


def segment_bootstrap(per, rows, split, iters=2000, seed=0):
    """라벨 구간 단위로 다시 뽑는 신뢰구간. 프레임은 서로 독립이 아니므로 프레임 수로 CI 를 내면 안 된다."""
    seg_of = {}
    segs = [r for r in rows if r['split'] == split and r['label'] != 'Ignore']
    for i, r in enumerate(segs):
        for f in range(r['start'], r['end'] + 1):
            seg_of[(r['seq'], f)] = i
    by_seg = defaultdict(lambda: [0, 0])
    for seq, f, _, o, _ in per:
        s = seg_of.get((seq, f))
        if s is not None:
            by_seg[s][0] += int(o); by_seg[s][1] += 1
    keys = list(by_seg)
    if len(keys) < 2:
        return (float('nan'), float('nan')), len(keys)
    rnd = random.Random(seed); vals = []
    for _ in range(iters):
        smp = [by_seg[rnd.choice(keys)] for _ in keys]
        tot = sum(b for _, b in smp)
        vals.append(100 * sum(a for a, _ in smp) / tot if tot else float('nan'))
    vals.sort()
    return (vals[int(0.025 * iters)], vals[int(0.975 * iters) - 1]), len(keys)


# ───────────────────────────────────────────────────────────── 사다리
def owners_R0(S, a, N):
    return {s: possession_track(S[s]['gtp'], S[s]['gtb'], S[s]['n'], a, N) for s in S}


def owners_pred(S, a, N, use_gt_ball):
    """예측 선수 + (GT 공 | 예측 공) → 소유자를 그 프레임의 GT id 로 변환"""
    out = {}
    for s, d in S.items():
        b = d['gtb'] if use_gt_ball else d['pb']
        # 와이드샷이 아니면 파이프라인이 공도 내보내지 않는다 → GT 공을 넣을 때도 같은 조건을 맞춘다
        if use_gt_ball:
            b = {f: c for f, c in b.items() if d['wide'].get(f, False)}
        own = possession_track(d['pp'], b, d['n'], a, N)
        out[s] = {f: (None if t is None else d['fm'][f].get(t, 'unmatched')) for f, t in own.items()}
    return out


def owners_logged(S):
    return {s: {f: (None if t is None else d['fm'][f].get(t, 'unmatched'))
                for f, t in d['po'].items()} for s, d in S.items()}


def sweep(S, labels, fn, select='balanced'):
    rows = []
    for a in ALPHAS:
        for N in NS:
            r = summarize(score(labels, fn(S, a, N)))
            rows.append((r[select], -N, -a, a, N, r))
    rows.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    return rows


# ───────────────────────────────────────────────────────────── 출력
def line(name, r, ci=None, nseg=None):
    s = (f"  {name:28s} acc {r['acc']:5.1f}%  player {r['acc_player']:5.1f}%  "
         f"none {r['acc_none']:5.1f}%  balanced {r['balanced']:5.1f}%")
    if ci:
        s += f"  [{ci[0]:.1f}, {ci[1]:.1f}] (구간 {nseg})"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='gamestate-2025 폴더')
    ap.add_argument('--labels', required=True)
    ap.add_argument('--pred', help='시퀀스별 frames.jsonl 이 있는 폴더 (<pred>/<SNGS-xxx>/frames.jsonl)')
    ap.add_argument('--gt-only', action='store_true', help='R0 만 (모델 불필요)')
    ap.add_argument('--select', default='balanced', choices=('balanced', 'acc'),
                    help="α·N 을 고르는 기준. 기본 balanced — None 이 절반 가까이라 acc 로 고르면 '아무도 아님'을 남발하는 값이 뽑힌다")
    ap.add_argument('--out', help='결과 JSON')
    a = ap.parse_args()

    rows, fl, seqs = load_labels(a.labels)
    dirs = find_seq_dirs(a.data, seqs)
    S = {}
    for s in sorted(seqs):
        n, gtp, gtb = load_gt(dirs[s])
        d = dict(n=n, gtp=gtp, gtb=gtb)
        if not a.gt_only:
            if not a.pred:
                sys.exit('--pred 가 필요하다 (또는 --gt-only)')
            fp = os.path.join(a.pred, s, 'frames.jsonl')
            if not os.path.isfile(fp):
                sys.exit(f'예측 없음: {fp}')
            pp, pb, po, wide = load_pred(fp)
            d.update(pp=pp, pb=pb, po=po, wide=wide,
                     fm={f: match_frame(pp.get(f, []), gtp.get(f, [])) for f in range(1, n + 1)},
                     tm=track_mapping(pp, gtp))
            for f in range(1, n + 1):
                d['fm'].setdefault(f, {})
        S[s] = d

    def sub(split):
        return {s: S[s] for s in fl[split]}

    print('=' * 92)
    print('  C4 공 소유자 판별 — SoccerNet-GSR · 사람 라벨 · 예측 입력 RT-DETR + BoT-SORT')
    for sp in ('val', 'test'):
        rs = [r for r in rows if r['split'] == sp]
        nf = lambda pred: sum(r['end'] - r['start'] + 1 for r in rs if pred(r['label']))
        print(f"  [{sp:4s}] 시퀀스 {len(fl[sp])} · 구간 {len(rs)} · 선수 {nf(lambda l: l not in ('None','Ignore'))}"
              f" / None {nf(lambda l: l == 'None')} / Ignore {nf(lambda l: l == 'Ignore')} 프레임")
    print('=' * 92)

    report = dict(select=a.select)
    ladders = [('R0 GT선수+GT공', lambda S_, x, N: owners_R0(S_, x, N))]
    if not a.gt_only:
        ladders += [('R1 예측선수+GT공', lambda S_, x, N: owners_pred(S_, x, N, True)),
                    ('R2 예측선수+예측공', lambda S_, x, N: owners_pred(S_, x, N, False))]

    # α·N 은 운용 단계(가장 아래 사다리)의 val 에서 고르고, 모든 단계에 같은 값을 쓴다.
    key_name, key_fn = ladders[-1]
    grid = sweep(sub('val'), fl['val'], key_fn, a.select)
    best_a, best_N = grid[0][3], grid[0][4]
    print(f"\n  α·N 결정 — {key_name} · val · 기준 {a.select}")
    for t in grid[:5]:
        print(f"    α={t[3]:.1f} N={t[4]:>2}  {a.select} {t[0]:5.1f}%  acc {t[5]['acc']:5.1f}%")
    print(f"  → α={best_a}, N={best_N} 를 test 에 고정 적용")
    report.update(alpha=best_a, N=best_N, grid=[(t[3], t[4], t[5]) for t in grid])

    for sp in ('val', 'test'):
        if not fl[sp]:
            continue
        print(f"\n  [{sp}]  α={best_a}, N={best_N}")
        report[sp] = {}
        for name, fn in ladders:
            per = score(fl[sp], fn(sub(sp), best_a, best_N))
            r = summarize(per); ci, ns = segment_bootstrap(per, rows, sp)
            print(line(name, r, ci, ns)); print(f"{'':32s}오답 {r['errors']}")
            report[sp][name] = dict(r, ci=ci, n_segments=ns)
        if not a.gt_only:
            per = score(fl[sp], owners_logged(sub(sp)))
            r = summarize(per); print(line('R2* 파이프라인 기록값(0.8,0)', r))
            report[sp]['R2* logged'] = r
            nw = sum(1 for s in fl[sp] for f, l in fl[sp][s].items() if l != 'Ignore' and not S[s]['wide'].get(f, False))
            print(f"{'':32s}라벨 프레임 중 와이드샷 아님(파이프라인이 분석 안 함): {nw}")
        # 시퀀스별 — 평균이 한 경기에 끌려가는지
        name, fn = ladders[-1]
        own = fn(sub(sp), best_a, best_N)
        print(f"    시퀀스별 ({name})")
        for s in sorted(fl[sp]):
            r = summarize(score({s: fl[sp][s]}, {s: own[s]}))
            print(f"      {s}  acc {r['acc']:5.1f}%  player {r['acc_player']:5.1f}%  none {r['acc_none']:5.1f}%  (n {r['n_player'] + r['n_none']})")

    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=1, default=str)
        print(f'\n  저장: {a.out}')


if __name__ == '__main__':
    main()
