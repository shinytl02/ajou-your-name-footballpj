"""
c4_sheet — 라벨링용 대조 시트 (c4_labeling.show 의 대안)

왜 따로 만드나
  c4_labeling.show 는 번호 태그를 박스 **위쪽 바깥**에 크게 그린다. 원거리 와이드샷에서
  선수가 겹쳐 서 있으면, 앞쪽(카메라 가까운) 선수의 태그가 뒤쪽 선수의 **발밑 공을 정확히
  덮는다.** SNGS-064 에서 실제로 19번의 프리킥 준비를 14번 소유로 잘못 읽었다.

  여기서는 ① 박스를 1px 로 얇게 ② 번호를 박스 **안쪽** 위에 작게 ③ 공 표시를 **맨 마지막**
  (맨 위)에, 공 자체는 가리지 않는 큰 원으로 그린다. 공 주변을 원본 2배로 확대한다.

쓰는 법
  python c4/c4_sheet.py --data <gamestate-2025> --seq SNGS-064 --out <폴더>
"""
from __future__ import annotations
import argparse, glob, os, sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'c3')); sys.path.insert(0, HERE)
import c4_gsr as G   # noqa: E402

COL = {'left': (255, 140, 30), 'right': (40, 40, 240), None: (200, 200, 200)}


def frame_boxes(arr, info, f):
    rows = arr[arr[:, 0] == f]
    pl, ball = [], None
    for _, t, x, y, w, h in rows:
        m = info[int(t)]
        if m['role'] == 'ball':
            ball = (x + w / 2, y + h / 2)
        elif m['role'] in ('player', 'goalkeeper'):
            pl.append((int(t), m['role'], m['team'], x, y, w, h))
    return pl, ball


def render(sd, f, arr, info, last_ball, half=115, scale=2):
    img = cv2.imread(os.path.join(sd, 'img1', f'{f:06d}.jpg'))
    pl, ball = frame_boxes(arr, info, f)
    c = ball or last_ball
    H, W = img.shape[:2]
    if c is None:
        c = (W / 2, H / 2)
    x0 = int(min(max(0, c[0] - half * 1.5), W - 3 * half)); y0 = int(min(max(0, c[1] - half), H - 2 * half))
    crop = img[y0:y0 + 2 * half, x0:x0 + 3 * half].copy()
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    for t, role, team, x, y, w, h in pl:
        X, Y, X2, Y2 = [int(v) for v in ((x - x0) * scale, (y - y0) * scale, (x + w - x0) * scale, (y + h - y0) * scale)]
        if X2 < 0 or Y2 < 0 or X > crop.shape[1] or Y > crop.shape[0]:
            continue                     # 확대 영역 밖의 선수는 그리지 않는다
        cv2.rectangle(crop, (X, Y), (X2, Y2), COL[team], 1)
        txt = f'{t}' + ('G' if role == 'goalkeeper' else '')
        # 박스 윗변이 잘린 경우에도 번호가 보이게 시트 안쪽으로 끌어온다 (클로즈업에서 번호가 사라지던 문제)
        X = min(max(X, 0), crop.shape[1] - 40); Y = min(max(Y, 0), crop.shape[0] - 30)
        cv2.putText(crop, txt, (X + 2, Y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4)
        cv2.putText(crop, txt, (X + 2, Y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    if ball is not None:
        bx, by = int((ball[0] - x0) * scale), int((ball[1] - y0) * scale)
        cv2.circle(crop, (bx, by), 22, (0, 255, 255), 1)
    tag = f'f{f}' + ('' if ball is not None else '  (no ball GT)')
    cv2.putText(crop, tag, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(crop, tag, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return crop, ball or last_ball


def sheets(sd, out, step=10, per=12, cols=3, cell_w=620):
    si = G.read_seqinfo(sd); arr, info = G.read_gt(sd, keep_roles=('player', 'goalkeeper', 'ball'))
    n = si['seqLength']; last = None; paths = []
    for st in range(1, n + 1, step * per):
        cells = []
        for f in range(st, min(n, st + step * per - 1) + 1, step):
            im, last = render(sd, f, arr, info, last)
            cells.append(cv2.resize(im, (cell_w, int(im.shape[0] * cell_w / im.shape[1]))))
        while len(cells) % cols:
            cells.append(np.zeros_like(cells[0]))
        sheet = np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)])
        p = os.path.join(out, f'z3_{si["name"]}_{st:04d}.png'); cv2.imwrite(p, sheet); paths.append(p)
    return paths


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True)
    ap.add_argument('--seq', nargs='+', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for s in a.seq:
        sd = glob.glob(os.path.join(a.data, '*', s))[0]
        print(s, len(sheets(sd, a.out)), 'sheets')
