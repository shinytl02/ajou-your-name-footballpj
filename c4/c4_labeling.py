"""
C4 공 소유자 라벨링 도우미 (Colab용). c3_baseline.py와 같은 폴더에 두고 사용.

라벨 규칙 (보고서와 동일)
  - 선수가 공을 명확히 컨트롤            -> 그 선수의 GT tracklet ID (정수)
  - 패스 중 / 명백한 루즈볼              -> None
  - 완전 가림 / 영상만으로 판단 불가      -> Ignore
  - 50/50 경합: 명확한 컨트롤 없음        -> None
                 영상 자체가 불명확        -> Ignore
라벨은 '구간(시작~끝 프레임)' 단위로 입력한다. validation / test는 서로 다른 시퀀스로 나눈다.
"""
import os, csv
from collections import defaultdict
import numpy as np
import cv2
import c3_baseline as C

RULES = __doc__
TEAM_COLOR = {'left': (255, 140, 30), 'right': (50, 50, 255), None: (200, 200, 200)}  # BGR
BALL_COLOR = (0, 255, 255)
FIELDS = ['seq', 'start', 'end', 'label', 'split', 'note']


class C4Labeler:
    def __init__(self, seq_dirs, label_path):
        self.dirs = {C.read_seqinfo(sd)['name']: sd for sd in seq_dirs}
        self.label_path = label_path
        self._gt = {}
        self.rows = []
        if os.path.exists(label_path):
            with open(label_path, newline='', encoding='utf-8') as f:
                for r in csv.DictReader(f):
                    r['start'], r['end'] = int(r['start']), int(r['end'])
                    self.rows.append(r)
            print(f'기존 라벨 {len(self.rows)}개 구간 불러옴')

    # ------------------------------------------------------------------ GT
    def gt(self, seq):
        """seq -> (frames dict {frame: [(tid, role, team, (x,y,w,h)), ...]}, info)"""
        if seq not in self._gt:
            arr, info = C.read_gt(self.dirs[seq], keep_roles=('player', 'goalkeeper', 'ball'))
            fr = defaultdict(list)
            for f, tid, x, y, w, h in arr:
                m = info[int(tid)]
                fr[int(f)].append((int(tid), m['role'], m['team'], (x, y, w, h)))
            self._gt[seq] = (fr, info)
        return self._gt[seq]

    # ------------------------------------------------------------ 화면 표시
    def _draw(self, img, boxes, frame_no, seq, header=True):
        for tid, role, team, (x, y, w, h) in boxes:
            x, y, w, h = int(x), int(y), int(w), int(h)
            if role == 'ball':
                cv2.circle(img, (x + w // 2, y + h // 2), max(10, w), BALL_COLOR, 3)
                continue
            col = TEAM_COLOR[team]
            cv2.rectangle(img, (x, y), (x + w, y + h), col, 3 if role == 'goalkeeper' else 2)
            txt = f'{tid}' + ('G' if role == 'goalkeeper' else '')
            sc = max(0.8, img.shape[1] / 1600)
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, sc, 2)
            cv2.rectangle(img, (x, y - th - 8), (x + tw + 6, y), col, -1)
            cv2.putText(img, txt, (x + 3, y - 5), cv2.FONT_HERSHEY_SIMPLEX, sc, (255, 255, 255), 2)
        if header:
            cv2.putText(img, f'{seq} f{frame_no}', (12, 36), cv2.FONT_HERSHEY_SIMPLEX,
                        max(1.0, img.shape[1] / 1400), (0, 255, 0), 3)
        return img

    def _ball_center(self, seq, f, fr, si, search=15):
        """f 프레임의 공 중심. 없으면 가까운 프레임(±search)의 공 위치를 대신 사용. 없으면 None"""
        for d in range(0, search + 1):
            for g in ((f,) if d == 0 else (f - d, f + d)):
                for b in fr.get(g, []):
                    if b[1] == 'ball':
                        x, y, w, h = b[3]
                        return x + w / 2, y + h / 2
        return None

    def show(self, seq, start, n=6, step=5, cols=3, cell_w=640, save_path=None, display=True,
             zoom=True, zoom_w=800):
        """
        start부터 step 간격으로 n장을 격자로 표시.
        박스 옆 숫자 = GT tracklet ID(라벨에 쓰는 값), 'G'=골키퍼, 노란 원 = 공.
        zoom=True면 공 주변(가로 zoom_w 픽셀, 원본 기준)만 잘라서 확대해 ID를 읽기 쉽게 한다. (cols=2, cell_w=900 권장)
        """
        si = C.read_seqinfo(self.dirs[seq]); fr, _ = self.gt(seq)
        cells = []
        for k in range(n):
            f = start + k * step
            if f < 1 or f > si['seqLength']:
                continue
            img = cv2.imread(os.path.join(self.dirs[seq], si['imDir'], f'{f:06d}{si["imExt"]}'))
            if img is None:
                continue
            img = self._draw(img, fr.get(f, []), f, seq, header=not zoom)
            if zoom:
                ctr = self._ball_center(seq, f, fr, si)
                if ctr is not None:
                    H, W = img.shape[:2]
                    cw = min(zoom_w, W); ch = int(cw * H / W)
                    x0 = int(min(max(0, ctr[0] - cw / 2), W - cw)); y0 = int(min(max(0, ctr[1] - ch / 2), H - ch))
                    img = img[y0:y0 + ch, x0:x0 + cw].copy()
                cv2.putText(img, f'{seq} f{f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            h = int(img.shape[0] * cell_w / img.shape[1])
            cells.append(cv2.resize(img, (cell_w, h)))
        if not cells:
            print('표시할 프레임이 없음'); return None
        h = cells[0].shape[0]
        while len(cells) % cols:
            cells.append(np.zeros_like(cells[0]))
        sheet = np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)])
        if save_path:
            cv2.imwrite(save_path, sheet)
        if display:
            import matplotlib.pyplot as plt
            plt.figure(figsize=(18, 6 * len(cells) / cols / 3 * 1.0 + 1)); plt.axis('off')
            plt.imshow(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB)); plt.show()
            return None   # 셀 마지막 값으로 배열이 출력되지 않게
        return sheet

    # ------------------------------------------------ 장면 후보 찾기 (힌트용)
    def suggest(self, seq, min_len=10, near=1.0, far=2.5):
        """
        공-발 거리 / 선수 키 비율로 프레임을 분류해 연속 구간을 보여준다. (라벨이 아니라 '어디를 볼지' 힌트)
          near: 가장 가까운 선수가 비율<near, 두 번째는 >=1.5   (단독 후보)
          contested: 두 명 이상이 비율<near                      (경합 후보)
          far: 가장 가까운 선수도 비율>=far                      (패스/루즈볼 후보)
          noball: 이 프레임에 공 GT 없음 (가림 후보)
        """
        fr, info = self.gt(seq)
        si = C.read_seqinfo(self.dirs[seq])
        cats = []
        for f in range(1, si['seqLength'] + 1):
            boxes = fr.get(f, [])
            ball = [b for b in boxes if b[1] == 'ball']
            pls = [b for b in boxes if b[1] in ('player', 'goalkeeper')]
            if not ball or not pls:
                cats.append('noball'); continue
            bx, by, bw, bh = ball[0][3]; c = np.array([bx + bw / 2, by + bh / 2])
            r = sorted(np.linalg.norm(c - np.array([x + w / 2, y + h])) / h for _, _, _, (x, y, w, h) in pls)
            if r[0] < near and (len(r) < 2 or r[1] < near):
                cats.append('contested')
            elif r[0] < near and (len(r) < 2 or r[1] >= 1.5):
                cats.append('near')
            elif r[0] >= far:
                cats.append('far')
            else:
                cats.append('mid')
        runs, s = [], 0
        for i in range(1, len(cats) + 1):
            if i == len(cats) or cats[i] != cats[s]:
                if i - s >= min_len and cats[s] != 'mid':
                    runs.append((cats[s], s + 1, i))
                s = i
        for cat, a, b in runs:
            print(f'{cat:10s} {a:4d} ~ {b:4d}  ({b - a + 1}프레임)')
        return runs

    # ------------------------------------------------------------ 라벨 입력
    def add(self, seq, start, end, label, split, note=''):
        """label: 선수 tracklet ID(정수) 또는 'None' 또는 'Ignore'. split: 'val' 또는 'test'."""
        if seq not in self.dirs:
            raise ValueError(f'없는 시퀀스: {seq}')
        if split not in ('val', 'test'):
            raise ValueError("split은 'val' 또는 'test'")
        si = C.read_seqinfo(self.dirs[seq]); fr, info = self.gt(seq)
        if not (1 <= start <= end <= si['seqLength']):
            raise ValueError(f'프레임 범위 오류 (1~{si["seqLength"]})')
        lab = str(label)
        if lab not in ('None', 'Ignore'):
            tid = int(lab)
            if tid not in info or info[tid]['role'] not in ('player', 'goalkeeper'):
                raise ValueError(f'{tid}는 이 시퀀스의 선수/골키퍼 ID가 아님')
            absent = sum(1 for f in range(start, end + 1) if not any(b[0] == tid for b in fr.get(f, [])))
            if absent:
                print(f'주의: 선수 {tid}의 GT 박스가 구간 내 {absent}프레임에서 없음')
            lab = str(tid)
        for r in self.rows:
            if r['seq'] == seq and not (end < r['start'] or start > r['end']):
                raise ValueError(f'기존 구간 {r["start"]}~{r["end"]}와 겹침')
            if r['seq'] == seq and r['split'] != split:
                raise ValueError(f'{seq}는 이미 {r["split"]}에 사용됨 (val/test는 시퀀스를 나눠야 함)')
        self.rows.append(dict(seq=seq, start=start, end=end, label=lab, split=split, note=note))
        self.rows.sort(key=lambda r: (r['seq'], r['start']))
        self._save()
        print(f'추가: {seq} {start}~{end} -> {lab} [{split}]')

    def remove(self, seq, start):
        n = len(self.rows)
        self.rows = [r for r in self.rows if not (r['seq'] == seq and r['start'] == start)]
        self._save(); print(f'삭제 {n - len(self.rows)}개')

    def _save(self):
        os.makedirs(os.path.dirname(self.label_path), exist_ok=True)
        with open(self.label_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(self.rows)

    # -------------------------------------------------------------- 현황
    def summary(self):
        for sp in ('val', 'test'):
            rs = [r for r in self.rows if r['split'] == sp]
            n = lambda f: sum(r['end'] - r['start'] + 1 for r in rs if f(r['label']))
            total = n(lambda l: True)
            print(f'[{sp}] 구간 {len(rs)}개, 시퀀스 {len({r["seq"] for r in rs})}개, 총 {total}프레임 '
                  f'(선수 {n(lambda l: l not in ("None", "Ignore"))} / None {n(lambda l: l == "None")} / Ignore {n(lambda l: l == "Ignore")})')
        both = {r['seq'] for r in self.rows if r['split'] == 'val'} & {r['seq'] for r in self.rows if r['split'] == 'test'}
        print('val/test 시퀀스 겹침:', sorted(both) if both else '없음 (OK)')

    def frame_labels(self):
        """평가용: {split: {seq: {frame: label}}} (label은 int 또는 'None'/'Ignore')"""
        out = {'val': defaultdict(dict), 'test': defaultdict(dict)}
        for r in self.rows:
            lab = r['label'] if r['label'] in ('None', 'Ignore') else int(r['label'])
            for f in range(r['start'], r['end'] + 1):
                out[r['split']][r['seq']][f] = lab
        return out
