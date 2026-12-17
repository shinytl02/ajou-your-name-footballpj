"""
c4_gsr — C4 를 SoccerNet-GSR 위에서 돌리기 위한 어댑터.

왜 필요한가
  `c3_baseline` 은 SoccerNet-Tracking(SNMOT) 형식을 읽는다 — `seqinfo.ini`,
  `gameinfo.ini`, `gt/gt.txt` 세 파일. 우리가 가진 데이터는 SoccerNet-GSR
  (`gamestate-2025`) 이고, 한 시퀀스의 정답이 `Labels-GameState.json` 한 파일에
  전부 들어 있다. 그래서 `c4_labeling.py` 와 `c4_baseline.py` 를 **고치지 않고**
  GSR 위에서 돌리려면 읽는 쪽만 바꿔 끼우면 된다.

쓰는 법 (노트북 맨 위)
    import sys
    ROOT = '/Users/minsoo/Desktop/who_dat_player'
    for d in ('c3', 'c4'):
        sys.path.insert(0, f'{ROOT}/{d}')
    import c4_gsr
    sys.modules['c3_baseline'] = c4_gsr      # c4_labeling 안의 `import c3_baseline as C` 를 바꿔친다
    import c4_labeling, c4_baseline

⚠ 데이터셋 경고
  GSR 과 SNMOT 는 다른 대회·다른 경기다. 여기서 나온 C4 수치를 TUN LIN 의
  C1~C3 수치와 **나란히 놓고 읽으면 안 된다.** 같은 영상에서 잰 값이 아니다.

GSR → SNMOT 용어 대응
  info.seq_length      -> seqLength        images[*].file_name -> 프레임 번호(1-based)
  annotations[*].track_id   -> tracklet id   attributes.role/team/jersey -> gameinfo
  bbox_image {x,y,w,h} -> gt.txt 의 x,y,w,h
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict

import numpy as np

# c3_baseline 에서 데이터 형식과 무관한 유틸만 그대로 쓴다.
try:
    from c3_baseline import iou_xywh, match_tracks_to_gt, read_mot_txt   # noqa: F401
except Exception:                                                        # pragma: no cover
    def iou_xywh(a, b):
        ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
        bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
        iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
        ih = max(0.0, min(ay2, by2) - max(ay1, by1))
        inter = iw * ih
        u = a[2] * a[3] + b[2] * b[3] - inter
        return inter / u if u > 0 else 0.0

    def read_mot_txt(path):
        rows = []
        if os.path.exists(path):
            for line in open(path):
                p = line.strip().split(',')
                if len(p) >= 6:
                    rows.append([float(v) for v in p[:6]])
        return np.array(rows) if rows else np.zeros((0, 6))

    def match_tracks_to_gt(pred_rows, gt_rows, thr=0.5):
        """scipy 가 없을 때의 탐욕 매칭. 프레임마다 IoU 큰 쌍부터 한 번씩 짝지운다.

        ⚠ Hungarian 과 결과가 미세하게 다를 수 있다. scipy 가 있으면 위의 import 가
           c3_baseline 쪽을 쓰므로 이 함수는 호출되지 않는다.
        """
        cnt = defaultdict(Counter)
        frames = np.unique(pred_rows[:, 0]) if len(pred_rows) else []
        for fr in frames:
            P = pred_rows[pred_rows[:, 0] == fr]
            G = gt_rows[gt_rows[:, 0] == fr]
            if len(G) == 0:
                continue
            pairs = sorted(((iou_xywh(p[2:6], g[2:6]), i, j)
                            for i, p in enumerate(P) for j, g in enumerate(G)),
                           reverse=True)
            used_p, used_g = set(), set()
            for v, i, j in pairs:
                if v < thr:
                    break
                if i in used_p or j in used_g:
                    continue
                used_p.add(i); used_g.add(j)
                cnt[int(P[i, 1])][int(G[j, 1])] += 1
        return {p: c.most_common(1)[0][0] for p, c in cnt.items()}


_CACHE: dict[str, dict] = {}


def _load(seq_dir: str) -> dict:
    """Labels-GameState.json 을 한 번만 읽고 캐시한다."""
    seq_dir = str(seq_dir).rstrip('/')
    if seq_dir not in _CACHE:
        # ⚠ json 하나가 파싱 후 수백 MB 다. 다 쥐고 있으면 164 시퀀스를 돌 때 메모리가 터진다(실제로 Killed).
        while len(_CACHE) >= 4:
            _CACHE.pop(next(iter(_CACHE)))
        with open(os.path.join(seq_dir, 'Labels-GameState.json'), encoding='utf-8') as f:
            _CACHE[seq_dir] = json.load(f)
    return _CACHE[seq_dir]


def _frame_of(file_name: str) -> int:
    """'000123.jpg' -> 123. GSR 의 image_id 는 전역 번호라 쓰지 않는다."""
    return int(os.path.splitext(os.path.basename(file_name))[0])


# ----------------------------------------------------------------- c3_baseline API
def read_seqinfo(seq_dir):
    d = _load(seq_dir)
    info = d['info']
    im0 = d['images'][0] if d['images'] else {}
    return dict(
        name=info.get('name', os.path.basename(str(seq_dir).rstrip('/'))),
        imDir=info.get('im_dir', 'img1'),
        imExt=info.get('im_ext', '.jpg'),
        seqLength=int(info.get('seq_length', len(d['images']))),
        imWidth=int(im0.get('width', 1920)),
        imHeight=int(im0.get('height', 1080)),
        frameRate=int(float(info.get('frame_rate', 25))),
    )


def parse_gameinfo(seq_dir):
    """tracklet id -> dict(role, team, jersey, raw). gameinfo.ini 대신 annotations 에서 모은다.

    ⚠ 한 tracklet 안에서 role/team 이 흔들리는 경우가 있어 **최빈값**으로 고정한다.
       프레임마다 다른 역할을 주면 라벨 검증(`add`)이 프레임 운에 따라 통과·실패한다.
    """
    d = _load(seq_dir)
    acc: dict[int, Counter] = defaultdict(Counter)
    for a in d['annotations']:
        at = a.get('attributes') or {}
        role = at.get('role')
        if role is None or a.get('track_id') is None:
            continue
        acc[int(a['track_id'])][(role, at.get('team'), at.get('jersey'))] += 1
    out = {}
    for tid, c in acc.items():
        role, team, jersey = c.most_common(1)[0][0]
        try:
            jersey = int(jersey) if jersey not in (None, '') else None
        except (TypeError, ValueError):
            jersey = None
        out[tid] = dict(role=role, team=team, jersey=jersey,
                        raw=f'{team or "-"} {role}' + (f' {jersey}' if jersey is not None else ''))
    return out


def read_gt(seq_dir, keep_roles=('player', 'goalkeeper')):
    """gt 배열 [frame, id, x, y, w, h] 와 info dict. SNMOT 판 read_gt 와 같은 계약."""
    d = _load(seq_dir)
    info = parse_gameinfo(seq_dir)
    frame_of_image = {im['image_id']: _frame_of(im['file_name']) for im in d['images']}
    rows = []
    for a in d['annotations']:
        tid = a.get('track_id')
        bb = a.get('bbox_image')
        f = frame_of_image.get(a.get('image_id'))
        if tid is None or bb is None or f is None:
            continue
        tid = int(tid)
        if tid in info and info[tid]['role'] in keep_roles:
            rows.append([f, tid, float(bb['x']), float(bb['y']), float(bb['w']), float(bb['h'])])
    rows.sort(key=lambda r: (r[0], r[1]))
    return (np.array(rows) if rows else np.zeros((0, 6))), info


# ----------------------------------------------------------------- 시퀀스 고르기
def game_index(data_root):
    """game_id -> [시퀀스 폴더]. GSR 의 train/valid/test 폴더 구분은 무시한다 —
    우리 분할 기준은 **경기**다. 같은 경기가 두 폴더에 걸쳐 있으면 누수가 된다."""
    games: dict[str, list[str]] = defaultdict(list)
    for split in ('train', 'valid', 'test'):
        base = os.path.join(data_root, split)
        if not os.path.isdir(base):
            continue
        for name in sorted(os.listdir(base)):
            sd = os.path.join(base, name)
            if not os.path.isfile(os.path.join(sd, 'Labels-GameState.json')):
                continue
            try:
                gid = str(_load(sd)['info'].get('game_id'))
            except Exception:
                continue
            games[gid].append(sd)
    return dict(games)


def seq_dirs_of_game(data_root, game_id):
    return game_index(data_root).get(str(game_id), [])


# ----------------------------------------------------------------- 설치 (C4·C5 공용)
def install():
    """`c3_baseline` 모듈 **자체**의 읽기 함수를 GSR 판으로 바꿔 끼운다.

    sys.modules 바꿔치기만 하면 c4_labeling·c4_baseline 처럼 `C.read_gt` 를 부르는 쪽은
    되지만, c3_baseline **안에서** read_gt 를 부르는 함수(register_reference_colors 등,
    C5 팀 판별이 씀)는 여전히 SNMOT 판을 부른다. 그래서 모듈 속성을 직접 교체한다.
    torso_color · classify_color · match_tracks_to_gt 같은 형식 무관 함수는 그대로 쓴다.

        import sys; sys.path[:0] = [f'{ROOT}/c3', f'{ROOT}/c4', f'{ROOT}/c5']
        import c4_gsr; C = c4_gsr.install()
        import c5_jersey, c5_pipeline        # 이후 import 하는 모듈은 전부 GSR 을 읽는다
    """
    import c3_baseline as C
    C.read_seqinfo = read_seqinfo
    C.parse_gameinfo = parse_gameinfo
    C.read_gt = read_gt
    C._GSR_INSTALLED = True
    return C
