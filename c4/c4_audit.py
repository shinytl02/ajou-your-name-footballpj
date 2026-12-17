"""
c4_audit — C4 초안 라벨 표본 검수 시트

왜
  labels_draft.csv 는 Claude 가 만든 초안이다. 112 구간을 전부 다시 보는 대신, 채점에 들어가는 구간
  (선수 번호 · None, Ignore 제외) 중 무작위 20개(val 10 · test 10, 시드 고정)를 사람이 확인한다.
  일치율이 높으면 초안을 labels_v1 로 확정하고 검수 결과(표본 크기·일치율)를 보고서에 함께 적는다.
  틀린 구간만 고치는 '불일치 구간만 다시 보기'는 규칙 쪽으로 정답을 끌어당길 수 있어 쓰지 않는다.

출력  <out>/audit_01.png ... audit_20.png  (구간마다 시작·중간·끝 3장, 위에 초안 라벨)
      <out>/audit.csv  (k, seq, start, end, split, draft, note, 확인)  ← '확인' 칸에 O 또는 맞는 라벨

쓰는 법
  python c4/c4_audit.py --data <gamestate-2025> --labels c4/labels_draft.csv --out outputs/c4_audit
"""
from __future__ import annotations
import argparse, csv, glob, os, random, sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'c3')); sys.path.insert(0, HERE)
import c4_gsr as G          # noqa: E402
from c4_sheet import render  # noqa: E402


def pick(rows, n_per=10, seed=2026):
    rnd = random.Random(seed); out = []
    for sp in ('val', 'test'):
        pool = [r for r in rows if r['split'] == sp and r['label'] != 'Ignore']
        out += sorted(rnd.sample(pool, min(n_per, len(pool))), key=lambda r: (r['seq'], int(r['start'])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--labels', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=10)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rows = list(csv.DictReader(open(a.labels, encoding='utf-8')))
    sel = pick(rows, a.n)
    cache = {}
    with open(os.path.join(a.out, 'audit.csv'), 'w', newline='', encoding='utf-8-sig') as fo:
        w = csv.writer(fo); w.writerow(['k', 'seq', 'start', 'end', 'split', 'draft', 'note', '확인'])
        for k, r in enumerate(sel, 1):
            s, st, en = r['seq'], int(r['start']), int(r['end'])
            if s not in cache:
                sd = glob.glob(os.path.join(a.data, '*', s))[0]
                arr, info = G.read_gt(sd, keep_roles=('player', 'goalkeeper', 'ball'))
                cache = {s: (sd, arr, info)}
            sd, arr, info = cache[s]
            cells, last = [], None
            for f in (st, (st + en) // 2, en):
                im, last = render(sd, f, arr, info, last)
                cells.append(cv2.resize(im, (620, int(im.shape[0] * 620 / im.shape[1]))))
            body = np.hstack(cells)
            head = np.full((44, body.shape[1], 3), 30, np.uint8)
            lab = r['label'] if r['label'] in ('None',) else f"player {r['label']}"
            txt = f"#{k:02d}  {s}  f{st}-{en}  [{r['split']}]   draft: {lab}"
            cv2.putText(head, txt, (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.imwrite(os.path.join(a.out, f'audit_{k:02d}.png'), np.vstack([head, body]))
            w.writerow([k, s, st, en, r['split'], r['label'], r.get('note', ''), ''])
            print(f'#{k:02d} {s} {st}-{en} {r["split"]} draft={r["label"]}')


if __name__ == '__main__':
    main()
