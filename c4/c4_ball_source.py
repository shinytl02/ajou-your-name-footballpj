"""
C4 공 입력 바꿔 보기 — 같은 선수 추적(frames.jsonl) 위에서 공 위치만 바꿔 소유자를 다시 계산하고 SNMOT 라벨로 채점 (CPU, 1분)

왜 (2026-11-14): 새 파이프라인 C4 test 77.6% 의 틀린 선수 프레임 중 13개가 '공 출력 없음'이었다.
   C2 gate 는 공을 놓친 뒤에도 내부적으로 hold(6)프레임까지 위치를 이어 가지만, 화면에는 첫 hold_emit(1)프레임만 내보낸다
   (허위경보를 줄이려는 표시 정책). C4 는 그 '표시된 공'만 받으므로 공이 발밑에 가려진 순간 소유자를 잃는다.
   → 표시(C2)와 소유자 판정(C4)을 떼어, C4 에는 gate 내부 위치를 주면 어떻게 되는지 잰다.

공 입력
  pipeline       : frames.jsonl 의 ball (지금 파이프라인이 C4 에 준 것)
  gate_emit1     : 공 후보 캐시로 gate(0.6/0.3, hold 6, emit 1)를 다시 돌림 — pipeline 과 거의 같아야 함 (재현 확인)
  gate_internal6 : 같은 gate 의 내부 위치 (hold 6 프레임까지 외삽 위치도 씀) — 화면 표시는 그대로 두고 C4 에만 줌
  gate_internalK : hold 를 K 로 늘린 gate 의 내부 위치 (K = 10, 15)
  gt             : 정답 공 (상한)
채점: c4_eval_pipeline 과 같은 규칙 (Ignore 제외, 예측 track → GT id 시퀀스 다수결). α=0.8, N=0 (파이프라인 기본) 고정 +
      참고로 val 에서 고른 α·N 을 test 에 적용. 구간 단위 짝 부트스트랩으로 pipeline 대비 차이의 95% 구간.

Colab:
  !python /content/wdp/c4/c4_ball_source.py --labels /content/c4_labels.csv --test-zip <test.zip> \
      --run-root <...>/c3_baseline/c4_eval/new --cand <...>/c3_baseline/ball_topk_ovn1536_all.json
"""
import os, sys, re, json, zipfile, argparse
from collections import defaultdict

ROOT = os.environ.get('WHO_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in ('', 'c2', 'c3', 'c4'):
    sys.path.insert(0, os.path.join(ROOT, d))
import numpy as np
from c4_eval_pipeline import load_labels, load_gt_players, load_pred, track_mapping, score_frames, acc, parts, seg_bootstrap, ALPHAS, NS
from c4_baseline import possession_track
from c2_ball_gate import BallGateStream


def load_gt_ball(test_zip, seq):
    Z = zipfile.ZipFile(test_zip)
    base = [n for n in Z.namelist() if f'/{seq}/gameinfo.ini' in n][0].rsplit('/', 1)[0]
    info = Z.read(base + '/gameinfo.ini').decode('utf-8', 'ignore')
    ids = {int(m.group(1)) for m in re.finditer(r'trackletID_(\d+)\s*=\s*ball', info, flags=re.I)}
    out = {}
    for line in Z.read(base + '/gt/gt.txt').decode().splitlines():
        p = line.strip().split(',')
        if len(p) > 5 and int(float(p[1])) in ids:
            x, y, w, h = map(float, p[2:6]); out[int(float(p[0]))] = (x + w / 2, y + h / 2)
    return out


def gate_ball(cands, n, hold=6, hold_emit=1):
    """cands {f: [[cx,cy,conf,w,h],...]} → {f: (cx,cy)}  (hold_emit=None 이면 내부 위치를 hold 프레임까지 전부)"""
    g = BallGateStream(0.6, 0.3, hold=hold, hold_emit=hold_emit); out = {}
    for f in range(1, n + 1):
        o = g.step(cands.get(f, []))
        if o is not None:
            out[f] = (o[0], o[1])
    return out


def paired_seg_diff(per_a, per_b, rows, split, B=2000, seed=0):
    """같은 프레임을 채점한 두 결과의 차이 (b − a), 구간 단위 부트스트랩"""
    segs = [(r['seq'], r['start'], r['end']) for r in rows if r['split'] == split]
    A = {(p[0], p[1]): p[3] for p in per_a}; Bm = {(p[0], p[1]): p[3] for p in per_b}
    tot = []
    for s, a, b in segs:
        keys = [k for k in A if k[0] == s and a <= k[1] <= b]
        if keys:
            tot.append((sum(A[k] for k in keys), sum(Bm[k] for k in keys), len(keys)))
    if not tot:
        return float('nan'), (float('nan'), float('nan'))
    d0 = 100 * (sum(t[1] for t in tot) - sum(t[0] for t in tot)) / sum(t[2] for t in tot)
    rng = np.random.RandomState(seed); v = []
    for _ in range(B):
        idx = rng.randint(0, len(tot), len(tot)); n = sum(tot[i][2] for i in idx)
        v.append(100 * (sum(tot[i][1] for i in idx) - sum(tot[i][0] for i in idx)) / n)
    return d0, (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', required=True); ap.add_argument('--test-zip', required=True)
    ap.add_argument('--run-root', required=True); ap.add_argument('--cand', required=True)
    a = ap.parse_args()
    rows, fl = load_labels(a.labels)
    seqs = sorted({s for sp in fl.values() for s in sp})
    cand = json.load(open(a.cand))
    S = {}
    for s in seqs:
        pp, pb, po, n = load_pred(os.path.join(a.run_root, s, 'frames.jsonl'))
        cs = {int(f): c for f, c in cand[s].items()} if s in cand else {}
        if not cs:
            print(f'⚠ {s}: 공 후보 캐시에 없음 → gate_* 는 공 없음으로 계산')
        balls = {'pipeline': pb, 'gate_emit1': gate_ball(cs, n, 6, 1), 'gate_internal6': gate_ball(cs, n, 6, None),
                 'gate_internal10': gate_ball(cs, n, 10, None), 'gate_internal15': gate_ball(cs, n, 15, None),
                 'gt': load_gt_ball(a.test_zip, s)}
        S[s] = dict(pp=pp, n=n, balls=balls, map=track_mapping(pp, load_gt_players(a.test_zip, s)))
        same = sum(1 for f in range(1, n + 1) if (f in pb) == (f in balls['gate_emit1']))
        print(f'{s}: 공 있는 프레임 pipeline {len(pb)} / gate_emit1 {len(balls["gate_emit1"])} / internal6 {len(balls["gate_internal6"])} / gt {len(balls["gt"])}'
              f'  (pipeline 과 공 유무 일치 {100 * same / max(n, 1):.1f}%)')

    def run(src, sp, al, N):
        lab = fl[sp]; og = {}
        for s in lab:
            own = possession_track(S[s]['pp'], S[s]['balls'][src], S[s]['n'], al, N)
            og[s] = {f: (None if own.get(f) is None else S[s]['map'].get(own.get(f), 'unmatched')) for f in lab[s]}
        return score_frames(lab, og)

    print('\n[α=0.8, N=0 고정 (파이프라인 기본)]   정확도 [구간 부트스트랩]  선수 / None   | pipeline 대비 (짝 비교)')
    base = {sp: run('pipeline', sp, 0.8, 0) for sp in ('val', 'test')}
    for src in ('pipeline', 'gate_emit1', 'gate_internal6', 'gate_internal10', 'gate_internal15', 'gt'):
        for sp in ('val', 'test'):
            per = run(src, sp, 0.8, 0); pa, npl, na, nn = parts(per); ci = seg_bootstrap(per, rows, sp)
            d, dci = paired_seg_diff(base[sp], per, rows, sp)
            tail = '' if src == 'pipeline' else f'   | {d:+.1f} [{dci[0]:+.1f}, {dci[1]:+.1f}]'
            print(f'  {src:16s} {sp:4s} {acc(per):5.1f} [{ci[0]:4.1f},{ci[1]:4.1f}]  {pa:5.1f} ({npl}) / {na:5.1f} ({nn}){tail}')

    print('\n[val 에서 α·N 고르고 test 고정]')
    for src in ('pipeline', 'gate_internal6', 'gate_internal10', 'gate_internal15'):
        grid = {(al, N): acc(run(src, 'val', al, N)) for al in ALPHAS for N in NS}
        best = max(grid, key=lambda k: (grid[k], -k[1], -k[0]))
        per = run(src, 'test', *best); pa, npl, na, nn = parts(per)
        print(f'  {src:16s} α={best[0]} N={best[1]:2d}  val {grid[best]:5.1f}  test {acc(per):5.1f}  (선수 {pa:5.1f} / None {na:5.1f})')
    print('\n⚠ test 는 구간 9개 남짓이라 구간이 ±15~20%p 다. 차이가 그 안이면 "효과 있음"이라고 말하지 말 것.')


if __name__ == '__main__':
    main()
