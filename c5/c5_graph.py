"""
C5 클립 단위 그래프 이름 채우기 (오프라인 / 지연 표시용 후처리, 모델 안 씀) — 2026-11-14

왜: c5_gap_analysis.graph_potential (평가용 29개, new_soc) 결과
     이름 없는 정답 선수 프레임 중 10.5% 는 그 선수가 클립 어딘가에서 '다른 트랙'으로 맞게 불렸다 (백필로는 못 채움).
     → 트랙 조각을 노드로 보고, 이름이 없는 조각에 '같은 팀 · 그 조각이 보이는 동안 다른 트랙에 안 떠 있는 이름' 중
       시간·위치로 가장 자연스럽게 이어지는 이름을 준다.

결과 (11/14, c5_eval_more.py 셀 2) → 기각 (기본 파이프라인에 안 넣음)
  TUNE 14 에서 고른 base 3.0 · speed 0.15 · margin 1.5. 평가용 29 (new_soc): 오프라인 백필 69.4 · 88.8 → +그래프 70.2 · 86.1
  (정확도 +0.7 [0.3, 1.4], 정밀도 −2.7 [−3.8, −1.8]), 3초 지연 +0.4 · −1.6. 새로 붙인 이름의 약 3/4 이 틀림.
  이유: 카메라가 움직여 화면 위치로는 몇 초 넘는 간격을 못 잇고, 같은 팀은 외형도 비슷해서 이어 줄 단서가 없다.

규칙 (graph_fill)
  1) 같은 트랙 백필 (c5_replay_identity.backfill, 같은 창)
  2) 트랙 조각 = track_id. 이름 있는 조각 = 이름 붙은 프레임의 다수 이름 (다른 이름이 max_other 넘게 섞이면 이름 없음 취급)
  3) 팀 라벨(team0/team1) ↔ 로스터 팀(left/right) 대응을 이름 있는 조각들의 다수결로 정함
  4) 이름 없는 조각 U (길이 ≥ min_len) 의 후보 이름 = U 의 팀에 해당하는 이름 중, U 가 보이는 동안 다른 조각에 떠 있지 않은 것
  5) 후보마다 이어짐 비용 = min over 그 이름의 조각 N (U 와 시간이 안 겹침):
        d / (base + speed × gap),  d = N 끝(또는 시작)과 U 시작(또는 끝) 발 위치 거리 / 박스 높이, gap = 사이 프레임 수
     비용 ≤ 1 인 후보만. 1등만 있거나 2등 비용 ≥ margin × 1등 이면 채택
  6) 비용이 작은 U 부터 붙이고, 붙일 때마다 그 이름이 차지한 시간을 갱신 (같은 이름이 동시에 두 조각에 붙지 않게)
  window: 지연 표시. U 의 프레임 f 에 이름을 띄우려면 그 이름의 근거(N 에 처음 이름이 뜬 프레임)가 f + window 이전이어야 함
          (None = 오프라인, 클립 끝까지 다 봄). ※ 4) 의 '안 떠 있음' 검사는 U 구간 전체를 보므로 엄밀한 실시간은 아님
"""
import os, sys, json, zipfile, math
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load_run(run_dir):
    """frames.jsonl + identity_log.json → pred {f: [(x1,y1,x2,y2,이름|None,tid)]}, team {(f, tid): team_color}"""
    from c5_eval_snmot import read_pred
    fj = os.path.join(run_dir, 'frames.jsonl')
    pred = read_pred(fj); team = {}
    for line in open(fj, encoding='utf-8'):
        r = json.loads(line); f = int(r['frame_num'])
        for t in r.get('tracks', []):
            team[(f, t['track_id'])] = t.get('team_color')
    return pred, team


def graph_fill(pred, team, window=None, max_other=0.2, min_len=5, base=1.5, speed=0.15, margin=1.5, backfill_first=True):
    from c5_replay_identity import backfill
    P = backfill(pred, window=window) if backfill_first else pred
    frames = defaultdict(list); names = defaultdict(Counter); first_named = {}; labs = defaultdict(Counter); box = {}
    for f in sorted(P):
        for r in P[f]:
            tid = r[5]; frames[tid].append(f); box[(f, tid)] = r[:4]
            if r[4] is not None:
                names[tid][r[4]] += 1
            lb = team.get((f, tid))
            if lb in ('team0', 'team1'):
                labs[tid][lb] += 1
    for f in sorted(pred):                                   # 이름 근거 시점 = 실시간 출력에서 처음 이름이 뜬 프레임
        for r in pred[f]:
            if r[4] is not None:
                first_named.setdefault((r[5], r[4]), f)
    tname = {}
    for tid, c in names.items():
        nm, k = c.most_common(1)[0]
        if (sum(c.values()) - k) / sum(c.values()) <= max_other:
            tname[tid] = nm
    lab = {tid: c.most_common(1)[0][0] for tid, c in labs.items() if c}
    side_votes = defaultdict(Counter)                        # 팀 라벨 -> 로스터 팀
    for tid, nm in tname.items():
        if tid in lab:
            side_votes[lab[tid]][nm.split('#')[0]] += len(frames[tid])
    side = {lb: c.most_common(1)[0][0] for lb, c in side_votes.items() if c and c.most_common(1)[0][1] > 2 * (sum(c.values()) - c.most_common(1)[0][1])}
    span = {tid: (fs[0], fs[-1]) for tid, fs in frames.items()}
    occ = defaultdict(list)                                  # 이름 -> [(시작, 끝, tid)]
    for tid, nm in tname.items():
        occ[nm].append((*span[tid], tid))

    def foot(b):
        return ((b[0] + b[2]) / 2, b[3], max(b[3] - b[1], 1.0))

    def link_cost(u, n):
        su, eu = span[u]; best = None
        for s, e, t in occ[n]:
            if e < su:
                gap = su - e; a, c = foot(box[(e, t)]), foot(box[(su, u)])
            elif s > eu:
                gap = s - eu; a, c = foot(box[(eu, u)]), foot(box[(s, t)])
            else:
                return None                                  # 시간이 겹침 → 같은 선수일 수 없음
            d = math.hypot(a[0] - c[0], a[1] - c[1]) / ((a[2] + c[2]) / 2)
            cost = d / (base + speed * gap)
            if best is None or cost < best[0]:
                best = (cost, t)
        return best

    props = []
    all_names = sorted(occ)
    for u, fs in frames.items():
        if u in tname or len(fs) < min_len:
            continue
        sd = side.get(lab.get(u))
        cands = []
        for n in all_names:
            if sd and n.split('#')[0] != sd:
                continue
            lc = link_cost(u, n)
            if lc is not None and lc[0] <= 1.0:
                cands.append((lc[0], n, lc[1]))
        if not cands:
            continue
        cands.sort()
        if len(cands) == 1 or cands[1][0] >= margin * max(cands[0][0], 1e-6):
            props.append((cands[0][0], u, cands[0][1], cands[0][2]))
    assigned = {}
    for cost, u, n, via in sorted(props):
        su, eu = span[u]
        if any(not (e < su or s > eu) for s, e, _ in occ[n]):   # 앞에서 붙인 것 때문에 이제 겹치면 건너뜀
            continue
        assigned[u] = (n, first_named.get((via, n), span[via][0]))
        occ[n].append((su, eu, u))
    out = {}
    for f, rows in P.items():
        new = []
        for r in rows:
            if r[4] is None and r[5] in assigned:
                n, t0 = assigned[r[5]]
                if window is None or f >= t0 - window:
                    r = (*r[:4], n, r[5])
            new.append(r)
        out[f] = new
    graph_fill.last = dict(unnamed_tracklets=sum(1 for u in frames if u not in tname), assigned=len(assigned), side=side)
    return out


# ───────────────────────────────────────────── 평가 (정답은 test.zip, 모델 안 씀)
def eval_graph(out_root, tag, seqs, test_zip, windows=(25, 75, 250, None), cfg=None, verbose=True):
    """같은 창의 백필만 vs 백필 + 그래프. 반환 {(창, 방식): {seq: score}}"""
    from c5_eval_snmot import parse_gameinfo, named_tracklets, read_gt, score_seq, summarize, paired_diff
    from c5_replay_identity import backfill
    Z = zipfile.ZipFile(test_zip); zn = Z.namelist(); res = defaultdict(dict); n_as = Counter()
    for s in seqs:
        rd = f'{out_root}/{tag}/{s}'
        if not os.path.exists(f'{rd}/frames.jsonl'):
            continue
        base = [n for n in zn if f'/{s}/gameinfo.ini' in n][0].rsplit('/', 1)[0]
        gt = read_gt(Z.read(base + '/gt/gt.txt').decode(), named_tracklets(parse_gameinfo(Z.read(base + '/gameinfo.ini').decode('utf-8', 'ignore'))))
        pred, team = load_run(rd)
        res[('실시간', '그대로')][s] = score_seq(gt, pred)
        for w in windows:
            res[(w, '백필')][s] = score_seq(gt, backfill(pred, window=w))
            res[(w, '백필+그래프')][s] = score_seq(gt, graph_fill(pred, team, window=w, **(cfg or {})))
            n_as[w] += graph_fill.last['assigned']
    if verbose:
        def line(k):
            t, ci = summarize(res[k]); return f'정확도 {t["acc"]:5.1f} [{ci["acc"][0]:4.1f},{ci["acc"][1]:4.1f}]  정밀도 {t["prec"]:5.1f} [{ci["prec"][0]:4.1f},{ci["prec"][1]:4.1f}]  이름뜸 {t["cov"]:5.1f}'
        print(f'[{tag}] {len(res[("실시간", "그대로")])}개 시퀀스, 설정 {cfg or "기본"}')
        print(f'  실시간 (참고)            {line(("실시간", "그대로"))}')
        for w in windows:
            nm = '오프라인' if w is None else f'{w}프레임({w / 25:g}초) 지연'
            d, (lo, hi) = paired_diff(res[(w, '백필')], res[(w, '백필+그래프')], 'acc')
            dp, (plo, phi) = paired_diff(res[(w, '백필')], res[(w, '백필+그래프')], 'prec')
            print(f'  {nm:14s} 백필        {line((w, "백필"))}')
            print(f'  {"":14s} +그래프     {line((w, "백필+그래프"))}  | 정확도 {d:+.1f} [{lo:+.1f},{hi:+.1f}] 정밀도 {dp:+.1f} [{plo:+.1f},{phi:+.1f}]  (이름 붙인 조각 {n_as[w]})')
    return res
