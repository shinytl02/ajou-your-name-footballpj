"""
C4(공 소유자) 재측정 — 실제 파이프라인 출력(frames.jsonl)을 SoccerNet-Tracking(SNMOT) 라벨로 채점한다.

왜: 예전 C4 숫자는 옛 추적 / 옛 gate 위에서 잰 것이라, 지금 파이프라인(새 추적 + gate hold6/emit1)의 C4 는 다시 재야 한다.
    (c4_eval.py 는 GSR 데이터용이라 SNMOT 라벨·test.zip 을 읽는 이 스크립트를 따로 둔다. 소유자 규칙은 c4_baseline.possession_track 그대로 쓴다)

입력
  --labels    c4_labels.csv  (열: seq,start,end,label,split,note — label = GT tracklet id | None | Ignore, split = val | test)
  --test-zip  SoccerNet tracking test.zip (gt/gt.txt, gameinfo.ini 를 읽는다)
  --run-root  <run-root>/<SNMOT-xxx>/frames.jsonl 이 있는 폴더 (run_pipeline.py 출력)
채점 규칙 (docs/c4-protocol.md 와 같음)
  Ignore 는 분모에서 뺌 / 선수 프레임은 '예측 track → GT id' 시퀀스 다수결 대응 / 정확도 = (선수 맞음 + None 맞음) / (선수 + None)
출력
  ① 파이프라인이 낸 소유자(owner_track_id) 그대로의 정확도 — val, test
  ② 같은 추적·공 위에서 α·N 을 val 에서 고르고 test 에 고정한 정확도 (예전 방식과 같은 규칙)
  구간 단위 부트스트랩 95% 구간
"""
import os, sys, csv, json, re, zipfile, argparse
from collections import defaultdict, Counter

ROOT = os.environ.get('WHO_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in ('', 'c2', 'c3', 'c4', 'c5'):
    sys.path.insert(0, os.path.join(ROOT, d))
import numpy as np

ALPHAS = tuple(round(a, 2) for a in np.arange(0.2, 1.55, 0.1))
NS = (0, 2, 5, 10, 15, 25, 40)


# ─────────────────────────────────────────────── 입력
def load_labels(path):
    """rows, {split: {seq: {frame: label}}}"""
    rows = []
    with open(path, newline='', encoding='utf-8-sig') as f:
        rd = csv.DictReader(f)
        need = {'seq', 'start', 'end', 'label', 'split'}
        if not need <= set(rd.fieldnames or []):
            sys.exit(f'헤더가 이상함: {rd.fieldnames} — 첫 줄은 seq,start,end,label,split,note 여야 한다 (쉼표로 구분)')
        for i, r in enumerate(rd, start=2):
            if not any((v or '').strip() for v in r.values() if isinstance(v, str)):
                continue                                       # 빈 줄
            try:
                r['start'], r['end'] = int(r['start']), int(r['end'])
                assert r['split'] in ('val', 'test') and r['seq'].startswith('SNMOT-')
            except Exception:
                sys.exit(f'{i}번째 줄이 형식에 안 맞음: {dict(r)}  (seq,start,end,label,split,note 가 쉼표로 구분돼야 하고 split 은 val 또는 test)')
            rows.append(r)
    fl = {'val': defaultdict(dict), 'test': defaultdict(dict)}
    for r in rows:
        lab = r['label'] if r['label'] in ('None', 'Ignore') else int(r['label'])
        for f in range(r['start'], r['end'] + 1):
            fl[r['split']][r['seq']][f] = lab
    return rows, fl


def load_gt_players(test_zip, seq):
    """{frame: [(gt_id, x, y, w, h)]} — 공(ball) 트랙릿을 뺀 모든 트랙릿"""
    Z = zipfile.ZipFile(test_zip)
    base = [n for n in Z.namelist() if f'/{seq}/gameinfo.ini' in n][0].rsplit('/', 1)[0]
    info = Z.read(base + '/gameinfo.ini').decode('utf-8', 'ignore')
    ball_ids = {int(m.group(1)) for m in re.finditer(r'trackletID_(\d+)\s*=\s*ball', info, flags=re.I)}
    out = defaultdict(list)
    for line in Z.read(base + '/gt/gt.txt').decode().splitlines():
        p = line.strip().split(',')
        if len(p) < 6:
            continue
        tid = int(float(p[1]))
        if tid in ball_ids:
            continue
        out[int(float(p[0]))].append((tid, *map(float, p[2:6])))
    return out


def load_pred(path):
    """frames.jsonl -> players {f:[(tid,x,y,w,h)]}, ball {f:(cx,cy)}, owner {f: tid|None}, n_frames"""
    players, ball, owner = {}, {}, {}
    n = 0
    for line in open(path, encoding='utf-8'):
        r = json.loads(line); f = int(r['frame_num']); n = max(n, f)
        players[f] = [(int(t['track_id']), t['bbox'][0], t['bbox'][1], t['bbox'][2] - t['bbox'][0], t['bbox'][3] - t['bbox'][1]) for t in r['tracks']]
        b = r.get('ball')
        if b:
            ball[f] = (b['cx'], b['cy']); owner[f] = b.get('owner_track_id')
        else:
            owner[f] = None
    return players, ball, owner, n


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = min(ax2, bx2) - max(a[0], b[0]), min(ay2, by2) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    i = iw * ih
    return i / (a[2] * a[3] + b[2] * b[3] - i)


def track_mapping(pred_players, gt_players, thr=0.5):
    """예측 track → GT id (시퀀스 전체 다수결, 프레임 안에서는 IoU 큰 쌍부터 탐욕 대응)"""
    cnt = defaultdict(Counter)
    for f, ps in pred_players.items():
        pairs = sorted(((iou(p[1:5], g[1:5]), p[0], g[0]) for p in ps for g in gt_players.get(f, [])), reverse=True)
        up, ug = set(), set()
        for v, pt, gid in pairs:
            if v < thr:
                break
            if pt in up or gid in ug:
                continue
            up.add(pt); ug.add(gid); cnt[pt][gid] += 1
    return {p: c.most_common(1)[0][0] for p, c in cnt.items()}


# ─────────────────────────────────────────────── 채점
def score_frames(labels, owner_gt):
    """labels {seq:{f:lab}}, owner_gt {seq:{f: gt_id|None}} → [(seq, f, 종류, 맞음)]"""
    per = []
    for seq, fl in labels.items():
        for f, lab in fl.items():
            if lab == 'Ignore':
                continue
            p = owner_gt[seq].get(f)
            if lab == 'None':
                per.append((seq, f, 'none', p is None, None if p is None else 'None인데 선수를 지목'))
            elif p == lab:
                per.append((seq, f, 'player', True, None))
            else:
                per.append((seq, f, 'player', False, '선수인데 None' if p is None else ('선수인데 짝 없는 track' if p == 'unmatched' else '선수인데 다른 선수')))
    return per


def acc(per):
    n = len(per)
    return 100 * sum(p[3] for p in per) / n if n else float('nan')


def parts(per):
    pl = [p for p in per if p[2] == 'player']; nn = [p for p in per if p[2] == 'none']
    return (100 * sum(p[3] for p in pl) / len(pl) if pl else float('nan'), len(pl),
            100 * sum(p[3] for p in nn) / len(nn) if nn else float('nan'), len(nn))


def seg_bootstrap(per, rows, split, B=2000, seed=0):
    """구간(라벨 한 줄) 단위 부트스트랩 95% 구간"""
    segs = [(r['seq'], r['start'], r['end']) for r in rows if r['split'] == split]
    by = defaultdict(list)
    for s, f, k, o, _e in per:
        for i, (sq, a, b) in enumerate(segs):
            if sq == s and a <= f <= b:
                by[i].append(o); break
    tot = [(sum(by[i]), len(by[i])) for i in range(len(segs)) if by[i]]
    if not tot:
        return (float('nan'), float('nan'))
    rng = np.random.RandomState(seed); v = []
    for _ in range(B):
        idx = rng.randint(0, len(tot), len(tot))
        c, n = sum(tot[i][0] for i in idx), sum(tot[i][1] for i in idx)
        v.append(100 * c / n)
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', required=True)
    ap.add_argument('--test-zip', required=True)
    ap.add_argument('--run-root', required=True)
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    from c4_baseline import possession_track
    rows, fl = load_labels(a.labels)
    seqs = sorted({s for sp in fl.values() for s in sp})
    S = {}
    for s in seqs:
        fj = os.path.join(a.run_root, s, 'frames.jsonl')
        if not os.path.exists(fj):
            sys.exit(f'없음: {fj} — 먼저 이 시퀀스를 파이프라인으로 돌려야 한다')
        pp, pb, po, n = load_pred(fj)
        gt = load_gt_players(a.test_zip, s)
        S[s] = dict(pp=pp, pb=pb, po=po, n=n, map=track_mapping(pp, gt))

    def to_gt(s, tid):
        return None if tid is None else S[s]['map'].get(tid, 'unmatched')

    res = {}
    # ① 파이프라인이 낸 소유자 그대로
    for sp in ('val', 'test'):
        lab = fl[sp]
        og = {s: {f: to_gt(s, S[s]['po'].get(f)) for f in lab[s]} for s in lab}
        per = score_frames(lab, og); pa, npl, na, nn = parts(per); ci = seg_bootstrap(per, rows, sp)
        res[f'pipeline_{sp}'] = dict(acc=acc(per), player=pa, none=na, n_player=npl, n_none=nn, ci=ci)
        print(f'[파이프라인 소유자 그대로] {sp:4s} 정확도 {acc(per):5.1f} [{ci[0]:4.1f}, {ci[1]:4.1f}]  선수 {pa:5.1f} ({npl}) / None {na:5.1f} ({nn})')
        err = Counter(p[4] for p in per if p[4])
        print('    틀린 유형:', dict(err))
        for r in rows:
            if r['split'] != sp or r['label'] == 'Ignore':
                continue
            seg = [p for p in per if p[0] == r['seq'] and r['start'] <= p[1] <= r['end']]
            if seg:
                e = Counter(p[4] for p in seg if p[4])
                print(f"    {r['seq']} {r['start']}-{r['end']} 라벨 {r['label']:>4s}: {sum(p[3] for p in seg)}/{len(seg)}" + (f'  {dict(e)}' if e else ''))

    # ①-진단: 틀린 선수 프레임이 '공을 못 찾음' 때문인지, '공은 있는데 선수와 멀다'인지, '선수 track 이 없다'인지
    import math
    for sp in ('val', 'test'):
        lab = fl[sp]
        og = {s: {f: to_gt(s, S[s]['po'].get(f)) for f in lab[s]} for s in lab}
        cat = Counter(); rows_d = []
        for sq, f, k, ok, err in score_frames(lab, og):
            if ok or k != 'player':
                continue
            L = lab[sq][f]; d = S[sq]; b = d['pb'].get(f)
            mine = [t for t in d['pp'].get(f, []) if d['map'].get(t[0]) == L]
            if b is None:
                c = '공 출력 없음(C2/gate)'
            elif not mine:
                c = '그 선수의 추적 track 없음(C3)'
            else:
                r = min(math.hypot(b[0] - (t[1] + t[3] / 2), b[1] - (t[2] + t[4])) / t[4] for t in mine)
                c = '공 있음, 정답 선수 거리비 < 0.8 (다른 선수가 더 가깝거나 추적 불일치)' if r < 0.8 else '공 있음, 정답 선수 거리비 ≥ 0.8 (규칙의 한계)'
            cat[(err, c)] += 1
        print(f'[틀린 선수 프레임 진단] {sp}')
        for (e, c), n in sorted(cat.items(), key=lambda x: -x[1]):
            print(f'    {n:3d}  {e} / {c}')

    # ② α·N 을 val 에서 고르고 test 고정
    def run(sp, al, N):
        lab = fl[sp]
        og = {}
        for s in lab:
            own = possession_track(S[s]['pp'], S[s]['pb'], S[s]['n'], al, N)
            og[s] = {f: to_gt(s, own.get(f)) for f in lab[s]}
        return score_frames(lab, og)
    grid = {(al, N): acc(run('val', al, N)) for al in ALPHAS for N in NS}
    best = max(grid, key=lambda k: (grid[k], -k[1], -k[0]))
    for sp in ('val', 'test'):
        per = run(sp, *best); pa, npl, na, nn = parts(per); ci = seg_bootstrap(per, rows, sp)
        res[f'selected_{sp}'] = dict(alpha=best[0], N=best[1], acc=acc(per), player=pa, none=na, ci=ci)
        print(f'[val 에서 고른 α={best[0]}, N={best[1]}] {sp:4s} 정확도 {acc(per):5.1f} [{ci[0]:4.1f}, {ci[1]:4.1f}]  선수 {pa:5.1f} ({npl}) / None {na:5.1f} ({nn})')
    # 파이프라인 기본값(α 0.8, N 0) 을 test 에서
    per = run('test', 0.8, 0); print(f'[파이프라인 기본 α=0.8, N=0 재계산] test 정확도 {acc(per):5.1f}  (① 과 같아야 정상)')
    if a.out:
        json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)
    return res


if __name__ == '__main__':
    main()
