"""
C5 '이름 없음'이 어디서 오나 — 저장된 실행 결과(frames.jsonl + identity_log.json)만 읽음, 모델 안 돌림 (Colab CPU 1~2분)

왜 (2026-11-13): SoccerNet 평가용 29개 실시간 결과 정확도 49.2 · 정밀도 90.5 에서
   정답 선수 프레임의 40.1% 가 '박스는 짝지어졌는데 이름이 없음', 5.2% 가 틀린 이름, 5.4% 가 검출 못함이다.
   오프라인 백필(전체)로도 14.8% 는 끝까지 이름이 없다.
   이름 없음 중에서 '이 선수는 이미 앞에서 (다른 트랙으로) 맞게 이름이 붙은 적이 있다'가 얼마나 되는지 보면
   외형 갤러리(확정된 선수의 외형을 기억해 두고, 새 트랙이 닮으면 이름을 바로 이어받기)로 되찾을 수 있는 상한을 알 수 있다.

분류 (정답 선수 프레임 하나당 하나)
  correct / wrong / no_box
  unnamed_known_other : 이름 없음. 이 선수는 앞 프레임에서 '다른 트랙'으로 맞는 이름이 붙은 적 있음 → 갤러리로 되찾을 수 있는 몫
  unnamed_known_same  : 이름 없음. 같은 트랙이 앞에서 맞는 이름이었다가 잃음(확정 취소 등)
  unnamed_late        : 이름 없음. 앞에서 알려진 적은 없지만 이 트랙이 나중에 이름을 얻음 (확정이 늦음 — 백필로만 됨)
  unnamed_never       : 이름 없음. 앞에서 알려진 적도 없고 이 트랙이 끝까지 이름을 못 얻음

Colab:
  import sys; sys.path.insert(0, '/content/wdp/c5')
  from c5_gap_analysis import gap_setting
  from c5_eval_snmot import EVAL
  gap_setting('/content/real_drive/MyDrive/rtdetr_models/c3_baseline/c5_eval', 'new_soc', EVAL, '/content/real_drive/MyDrive/SoccerNet/tracking/test.zip')
  graph_potential(...같은 인자...)   # 그래프로 클립 전체 이름을 정하면 얼마나 더 얻을 수 있나 (상한)
"""
import os, sys, json, zipfile
from collections import Counter, defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c5_eval_snmot import parse_gameinfo, named_tracklets, read_gt, read_pred, iou_matrix, EVAL, TUNE  # noqa: E402


def gap_seq(gt, pred, iou_th=0.5):
    from scipy.optimize import linear_sum_assignment
    ever = set()
    for rows in pred.values():
        for r in rows:
            if r[4] is not None:
                ever.add(r[5])
    known = {}                     # 선수 이름 -> 마지막으로 맞게 이름이 붙은 (프레임, 트랙)
    C = Counter(); gaps = []
    for f in sorted(gt):
        G = gt[f]; P = pred.get(f, [])
        hit = {}
        if P:
            M = iou_matrix([g[:4] for g in G], [p[:4] for p in P])
            gi, pi = linear_sum_assignment(-M)
            hit = {a: b for a, b in zip(gi, pi) if M[a, b] >= iou_th}
        upd = []
        for a, g in enumerate(G):
            who = g[4]
            if a not in hit:
                C['no_box'] += 1; continue
            p = P[hit[a]]; nm, tid = p[4], p[5]
            if nm is not None:
                if nm == who:
                    C['correct'] += 1; upd.append((who, f, tid))
                else:
                    C['wrong'] += 1
                continue
            if who in known:
                kf, ktid = known[who]
                if ktid != tid:
                    C['unnamed_known_other'] += 1; gaps.append(f - kf)
                else:
                    C['unnamed_known_same'] += 1
            else:
                C['unnamed_late' if tid in ever else 'unnamed_never'] += 1
        for who, f_, tid in upd:                       # 이번 프레임 결과는 다음 프레임부터 '알려진 것'
            known[who] = (f_, tid)
    return C, gaps


def gap_setting(out_root, tag, seqs, test_zip):
    Z = zipfile.ZipFile(test_zip); zn = Z.namelist()
    tot = Counter(); gaps = []; per = {}
    for s in seqs:
        fj = f'{out_root}/{tag}/{s}/frames.jsonl'
        if not os.path.exists(fj):
            print('없음:', fj); continue
        base = [n for n in zn if f'/{s}/gameinfo.ini' in n][0].rsplit('/', 1)[0]
        nm = named_tracklets(parse_gameinfo(Z.read(base + '/gameinfo.ini').decode('utf-8', 'ignore')))
        C, g = gap_seq(read_gt(Z.read(base + '/gt/gt.txt').decode(), nm), read_pred(fj))
        tot.update(C); gaps += g; per[s] = C
    n = sum(tot.values())
    order = ['correct', 'wrong', 'unnamed_known_other', 'unnamed_known_same', 'unnamed_late', 'unnamed_never', 'no_box']
    print(f'[{tag}] 정답 선수 프레임 {n} ({len(per)}개 시퀀스)')
    for k in order:
        print(f'  {k:22s}{tot[k]:8d}  {100 * tot[k] / max(n, 1):5.1f}%')
    if gaps:
        g = np.array(gaps)
        print(f'  ↳ known_other: 마지막으로 맞게 불린 뒤 지난 프레임 중앙값 {np.median(g):.0f}, 25프레임(1초) 이내 {100 * np.mean(g <= 25):.0f}%, 250(10초) 이내 {100 * np.mean(g <= 250):.0f}%')
    acc = 100 * tot['correct'] / max(n, 1)
    print(f'  지금 정확도 {acc:.1f} → known_other 를 모두 되찾으면 상한 {acc + 100 * tot["unnamed_known_other"] / max(n, 1):.1f} '
          f'(+ known_same 까지 {acc + 100 * (tot["unnamed_known_other"] + tot["unnamed_known_same"]) / max(n, 1):.1f})')
    return tot, per


# ───────────────────────────────────────────── 그래프(클립 전체 이름 정하기)를 만들 가치가 있나 — 상한 재기 (2026-11-14)
def graph_potential_seq(gt, pred, iou_th=0.5):
    """반환 Counter
      named_any_other : 이름 없는 프레임. 이 선수가 클립 어딘가(앞·뒤 상관없이)에서 '다른 트랙'으로 맞게 불린 적 있음 → 오프라인 그래프 상한
      named_same_only : 이름 없는 프레임. 같은 트랙에서만 맞게 불림 (백필이 이미 다룸)
      never_anywhere  : 이름 없는 프레임. 클립 내내 어느 트랙에서도 맞게 불린 적 없음 (번호를 못 읽음 — 그래프로도 못 함)
      dup_frames / dup_wrong : 이름이 뜬 정답 선수 프레임 중 같은 이름이 같은 프레임에 2개 이상 트랙에 붙은 것 / 그중 틀린 것
    """
    from scipy.optimize import linear_sum_assignment
    match = {}                                          # (f, gt index) -> pred row
    right = defaultdict(set)                            # 선수 이름 -> 맞게 불린 트랙들
    for f, G in gt.items():
        P = pred.get(f, [])
        if not P:
            continue
        M = iou_matrix([g[:4] for g in G], [p[:4] for p in P])
        gi, pi = linear_sum_assignment(-M)
        for a, b in zip(gi, pi):
            if M[a, b] >= iou_th:
                match[(f, a)] = P[b]
                if P[b][4] == G[a][4]:
                    right[G[a][4]].add(P[b][5])
    C = Counter()
    for f, G in gt.items():
        names_now = Counter(p[4] for p in pred.get(f, []) if p[4] is not None)
        for a, g in enumerate(G):
            p = match.get((f, a))
            if p is None:
                continue
            if p[4] is None:
                tr = right.get(g[4], set())
                C['named_any_other' if tr - {p[5]} else ('named_same_only' if tr else 'never_anywhere')] += 1
            elif names_now[p[4]] >= 2:
                C['dup_frames'] += 1; C['dup_wrong'] += (p[4] != g[4])
            C['matched'] += 1; C['named'] += (p[4] is not None); C['wrong'] += (p[4] is not None and p[4] != g[4])
    return C


def graph_potential(out_root, tag, seqs, test_zip):
    Z = zipfile.ZipFile(test_zip); zn = Z.namelist(); tot = Counter(); n_all = 0
    for s in seqs:
        fj = f'{out_root}/{tag}/{s}/frames.jsonl'
        if not os.path.exists(fj):
            continue
        base = [n for n in zn if f'/{s}/gameinfo.ini' in n][0].rsplit('/', 1)[0]
        gt = read_gt(Z.read(base + '/gt/gt.txt').decode(), named_tracklets(parse_gameinfo(Z.read(base + '/gameinfo.ini').decode('utf-8', 'ignore'))))
        n_all += sum(len(v) for v in gt.values())
        tot.update(graph_potential_seq(gt, read_pred(fj)))
    pct = lambda k: 100 * tot[k] / max(n_all, 1)
    print(f'[{tag}] 정답 선수 프레임 {n_all}')
    print(f'  이름 없음 중 — 다른 트랙으로 클립 어딘가에서 맞게 불린 선수 {pct("named_any_other"):5.1f}%  ← 오프라인 그래프로 더 얻을 수 있는 상한')
    print(f'               — 같은 트랙에서만 불림(백필 몫)          {pct("named_same_only"):5.1f}%')
    print(f'               — 클립 내내 아무 트랙도 못 부름           {pct("never_anywhere"):5.1f}%  ← 그래프로도 안 됨 (번호 인식 문제)')
    print(f'  같은 이름이 같은 프레임에 2개 이상: {pct("dup_frames"):4.1f}% (그중 틀림 {100 * tot["dup_wrong"] / max(tot["dup_frames"], 1):4.1f}%) '
          f'| 전체 틀린 이름 {pct("wrong"):4.1f}% 중 중복 때문 {100 * tot["dup_wrong"] / max(tot["wrong"], 1):4.1f}%  ← 실시간 모순 제거로 고칠 수 있는 상한')
    return tot
