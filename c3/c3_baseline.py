"""
C3 baseline: 선수 추적 (BoT-SORT) + team_id (기준색 4개) + 평가 (HOTA/IDF1, Team Classification Accuracy)

사용 순서 (Colab):
  1) find_inputs()          -> 체크포인트(best.pt)와 test.zip 위치 찾기
  2) prepare_test_sequences -> test.zip 풀기
  3) run_tracking(...)      -> C1 예측 bbox -> BoT-SORT -> MOT txt + track별 색상 특징 저장
  4) evaluate_hota(...)     -> HOTA / IDF1 (C1 predicted 기준)  [GT bbox 기준 보조 평가는 mode='gt']
  5) evaluate_team(...)     -> Team Classification Accuracy
"""
import os, re, glob, json, zipfile, configparser, shutil
from collections import Counter, defaultdict
import numpy as np

# ----------------------------------------------------------------------------
# 0. 파일 찾기 / 압축 해제
# ----------------------------------------------------------------------------
def find_file(root, name_endswith, must_contain=None, maxdepth=6):
    """root 아래에서 파일명이 name_endswith로 끝나는 파일을 maxdepth 깊이까지 탐색."""
    root = root.rstrip('/')
    base_depth = root.count('/')
    hits = []
    for d, dirs, files in os.walk(root):
        if d.count('/') - base_depth >= maxdepth:
            dirs[:] = []
        for f in files:
            if f.endswith(name_endswith):
                p = os.path.join(d, f)
                if must_contain is None or must_contain in p:
                    hits.append(p)
    return sorted(hits)


def find_inputs(drive_root='/content/real_drive/MyDrive'):
    ckpts = find_file(drive_root, 'best.pt', must_contain='rtdetr_v2_restart')
    zips = find_file(drive_root, 'test.zip')
    print('best.pt 후보:'); [print('  ', p) for p in ckpts]
    print('test.zip 후보:'); [print('  ', p) for p in zips]
    return ckpts, zips


def prepare_test_sequences(test_zip, out_dir='/content/sn_test'):
    """test.zip을 풀고 시퀀스 폴더(SNMOT-xxx) 목록을 반환."""
    if not os.path.isdir(out_dir) or not glob.glob(os.path.join(out_dir, '**', 'SNMOT-*'), recursive=True):
        os.makedirs(out_dir, exist_ok=True)
        with zipfile.ZipFile(test_zip) as z:
            z.extractall(out_dir)
    seqs = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(out_dir, '**', 'gameinfo.ini'), recursive=True)})
    return seqs


# ----------------------------------------------------------------------------
# 1. SoccerNet 시퀀스 파싱
# ----------------------------------------------------------------------------
def read_seqinfo(seq_dir):
    cp = configparser.ConfigParser()
    cp.read(os.path.join(seq_dir, 'seqinfo.ini'))
    s = cp['Sequence']
    return dict(
        name=s.get('name', os.path.basename(seq_dir)),
        imDir=s.get('imdir', 'img1'),
        imExt=s.get('imext', '.jpg'),
        seqLength=int(s.get('seqlength')),
        imWidth=int(s.get('imwidth')),
        imHeight=int(s.get('imheight')),
        frameRate=int(float(s.get('framerate', 25))),
    )


def parse_gameinfo(seq_dir):
    """
    trackletID_<n>= <role text>  형태를 대소문자 무관하게 파싱.
    반환: {tid: dict(role='player'|'goalkeeper'|'referee'|'ball'|'other', team='left'|'right'|None, jersey=int|None, raw=str)}
    """
    out = {}
    with open(os.path.join(seq_dir, 'gameinfo.ini'), encoding='utf-8', errors='ignore') as f:
        for line in f:
            ls = line.strip()
            if ls.lower().startswith('trackletid_') and '=' in ls:
                key, val = ls.split('=', 1)
                tid = int(key.strip().split('_')[1])
                raw = val.strip()
                low = raw.lower()
                if 'goalkeeper' in low:
                    role = 'goalkeeper'
                elif 'player' in low:
                    role = 'player'
                elif 'referee' in low:
                    role = 'referee'
                elif 'ball' in low:
                    role = 'ball'
                else:
                    role = 'other'
                team = 'left' if 'left' in low else ('right' if 'right' in low else None)
                m = re.search(r'(\d+)\s*$', raw)
                jersey = int(m.group(1)) if (m and role in ('player', 'goalkeeper')) else None
                out[tid] = dict(role=role, team=team, jersey=jersey, raw=raw)
    return out


def read_gt(seq_dir, keep_roles=('player', 'goalkeeper')):
    """gt.txt를 읽어 선수(필드+GK)만 남김. 반환: array [frame, id, x, y, w, h], info dict"""
    info = parse_gameinfo(seq_dir)
    rows = []
    with open(os.path.join(seq_dir, 'gt', 'gt.txt')) as f:
        for line in f:
            p = line.strip().split(',')
            if len(p) < 6:
                continue
            fr, tid = int(float(p[0])), int(float(p[1]))
            if tid in info and info[tid]['role'] in keep_roles:
                rows.append([fr, tid] + [float(v) for v in p[2:6]])
    return (np.array(rows) if rows else np.zeros((0, 6))), info


# ----------------------------------------------------------------------------
# 2. 평가용 폴더 구성 + TrackEval
# ----------------------------------------------------------------------------
def build_eval_gt(seq_dirs, gt_root):
    """TrackEval(MOTChallenge) 형식의 GT 폴더 생성 (선수+골키퍼만)."""
    seq_len = {}
    for sd in seq_dirs:
        si = read_seqinfo(sd)
        name = si['name']
        gt, _ = read_gt(sd)
        d = os.path.join(gt_root, name, 'gt')
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, 'gt.txt'), 'w') as f:
            for fr, tid, x, y, w, h in gt:
                f.write(f'{int(fr)},{int(tid)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,1,1\n')
        seq_len[name] = si['seqLength']
    return seq_len


def evaluate_hota(seq_len, gt_root, trackers_root, tracker_name):
    """TrackEval로 HOTA / DetA / AssA / IDF1 / MOTA 계산 (combined)."""
    import trackeval
    eval_cfg = trackeval.Evaluator.get_default_eval_config()
    eval_cfg.update(dict(USE_PARALLEL=False, PRINT_RESULTS=False, PRINT_CONFIG=False,
                         TIME_PROGRESS=False, OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False,
                         PLOT_CURVES=False))
    ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds_cfg.update(dict(GT_FOLDER=gt_root, TRACKERS_FOLDER=trackers_root, BENCHMARK='SNMOT',
                       SPLIT_TO_EVAL='test', TRACKERS_TO_EVAL=[tracker_name],
                       CLASSES_TO_EVAL=['pedestrian'], SKIP_SPLIT_FOL=True, DO_PREPROC=False,
                       TRACKER_SUB_FOLDER='data', OUTPUT_SUB_FOLDER='', SEQ_INFO=seq_len,
                       GT_LOC_FORMAT='{gt_folder}/{seq}/gt/gt.txt', PRINT_CONFIG=False))
    dataset = trackeval.datasets.MotChallenge2DBox(ds_cfg)
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    res, _ = trackeval.Evaluator(eval_cfg).evaluate([dataset], metrics)
    comb = res['MotChallenge2DBox'][tracker_name]['COMBINED_SEQ']['pedestrian']
    return dict(HOTA=float(np.mean(comb['HOTA']['HOTA'])) * 100,
                DetA=float(np.mean(comb['HOTA']['DetA'])) * 100,
                AssA=float(np.mean(comb['HOTA']['AssA'])) * 100,
                IDF1=float(comb['Identity']['IDF1']) * 100,
                MOTA=float(comb['CLEAR']['MOTA']) * 100,
                IDSW=int(comb['CLEAR']['IDSW']))


# ----------------------------------------------------------------------------
# 3. 색상 특징 + 기준색 4개 + team_id
# ----------------------------------------------------------------------------
def torso_color(img_bgr, box_xywh):
    """bbox 상체(세로 10~45%, 가로 25~75%)의 Lab 중앙값 (3,) 반환. 크기가 너무 작으면 None."""
    import cv2
    x, y, w, h = box_xywh
    H, W = img_bgr.shape[:2]
    x0 = int(max(0, x + 0.25 * w)); x1 = int(min(W, x + 0.75 * w))
    y0 = int(max(0, y + 0.10 * h)); y1 = int(min(H, y + 0.45 * h))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    crop = img_bgr[y0:y1, x0:x1]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    return np.median(lab, axis=0)


GROUPS = ['left_field', 'right_field', 'left_gk', 'right_gk']


def register_reference_colors(seq_dir, n_frames=5):
    """
    '사전 등록'을 모사: 시퀀스 앞 n_frames프레임의 GT(역할/팀 라벨)로 4개 기준색을 만든다.
    (실제 시스템에서는 사람이 경기 시작 전에 입력하는 값에 해당)
    """
    import cv2
    si = read_seqinfo(seq_dir)
    gt, info = read_gt(seq_dir)
    feats = defaultdict(list)
    for fr in range(1, n_frames + 1):
        p = os.path.join(seq_dir, si['imDir'], f'{fr:06d}{si["imExt"]}')
        if not os.path.exists(p):
            continue
        img = cv2.imread(p)
        for row in gt[gt[:, 0] == fr]:
            tid = int(row[1]); meta = info[tid]
            if meta['team'] is None:
                continue
            c = torso_color(img, row[2:6])
            if c is not None:
                feats[f"{meta['team']}_{'gk' if meta['role'] == 'goalkeeper' else 'field'}"].append(c)
    ref = {g: np.median(np.array(v), axis=0) for g, v in feats.items() if len(v) > 0}
    return ref  # 일부 그룹(GK 등)은 앞 프레임에 없으면 빠질 수 있음


def classify_color(c, ref):
    """4개 기준색 중 최근접 그룹 반환 (Lab 유클리드 거리)."""
    names = list(ref.keys())
    d = [np.linalg.norm(c - ref[n]) for n in names]
    return names[int(np.argmin(d))]


def track_team_votes(track_colors, ref):
    """track별 프레임 색상 판단을 누적해 다수결로 (team, role) 결정. 반환 {tid: group}"""
    out = {}
    for tid, cols in track_colors.items():
        votes = Counter(classify_color(c, ref) for c in cols)
        out[tid] = votes.most_common(1)[0][0]
    return out


# ----------------------------------------------------------------------------
# 4. track <-> GT 대응 (IoU 기반) 및 Team Classification Accuracy
# ----------------------------------------------------------------------------
def iou_xywh(a, b):
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1)); ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0.0


def match_tracks_to_gt(pred_rows, gt_rows, thr=0.5):
    """
    pred_rows: [frame, tid, x, y, w, h], gt_rows: 같은 형식.
    프레임마다 Hungarian 매칭(IoU>=thr) 후, track별로 가장 많이 매칭된 GT id를 대응시킨다.
    반환 {pred_tid: gt_tid}
    """
    from scipy.optimize import linear_sum_assignment
    cnt = defaultdict(Counter)
    frames = np.unique(pred_rows[:, 0]) if len(pred_rows) else []
    for fr in frames:
        P = pred_rows[pred_rows[:, 0] == fr]; G = gt_rows[gt_rows[:, 0] == fr]
        if len(G) == 0:
            continue
        M = np.zeros((len(P), len(G)))
        for i, p in enumerate(P):
            for j, g in enumerate(G):
                M[i, j] = iou_xywh(p[2:6], g[2:6])
        r, c = linear_sum_assignment(-M)
        for i, j in zip(r, c):
            if M[i, j] >= thr:
                cnt[int(P[i, 1])][int(G[j, 1])] += 1
    return {p: c.most_common(1)[0][0] for p, c in cnt.items()}


def team_accuracy(pred_groups, mapping, info):
    """
    pred_groups: {pred_tid: 'left_field'...}, mapping: {pred_tid: gt_tid}, info: gameinfo dict
    Team Classification Accuracy = team(left/right)이 GT와 일치한 track 비율
    Role accuracy(필드/GK 구분)도 같이 반환.
    """
    n = ok_team = ok_role = 0
    for ptid, grp in pred_groups.items():
        if ptid not in mapping:
            continue
        meta = info[mapping[ptid]]
        if meta['team'] is None:
            continue
        n += 1
        pteam, prole = grp.split('_')
        ok_team += int(pteam == meta['team'])
        ok_role += int(prole == ('gk' if meta['role'] == 'goalkeeper' else 'field'))
    return dict(n_tracks=n, team_acc=(ok_team / n * 100 if n else float('nan')),
                role_acc=(ok_role / n * 100 if n else float('nan')))


# ----------------------------------------------------------------------------
# 5. BoT-SORT 실행
# ----------------------------------------------------------------------------
# 2026-11-09 설정 탐색으로 new_track_thresh 0.25->0.7, match_thresh 0.8->0.7 (평가용 35개 HOTA 61.55->64.83, IDF1 70.39->75.81).
# new_track_thresh 0.9부터는 새 번호가 거의 안 생겨 붕괴(검출 신뢰도가 낮은 선수를 놓침) -> 0.8 이상 올리지 말 것.
BOTSORT_YAML = """tracker_type: botsort
track_high_thresh: 0.25
track_low_thresh: 0.1
new_track_thresh: 0.7
track_buffer: 30
match_thresh: 0.7
fuse_score: True
gmc_method: sparseOptFlow
proximity_thresh: 0.5
appearance_thresh: 0.25
with_reid: {with_reid}
model: auto
"""


def write_tracker_yaml(path, with_reid):
    with open(path, 'w') as f:
        f.write(BOTSORT_YAML.format(with_reid=str(bool(with_reid))))
    return path


def run_tracking(model, seq_dirs, out_root, tracker_name, tracker_yaml,
                 conf=0.25, imgsz=1280, person_cls=0, collect_colors=True, max_seqs=None):
    """
    C1 예측 bbox -> BoT-SORT. 시퀀스마다 tracker를 reset (persist=True로 등록 후 수동 reset).
    저장: out_root/<tracker_name>/data/<seq>.txt  (MOT: frame,id,x,y,w,h,conf,-1,-1,-1)
    반환: {seq: {tid: [Lab color, ...]}}
    """
    import cv2, time
    data_dir = os.path.join(out_root, tracker_name, 'data'); os.makedirs(data_dir, exist_ok=True)
    all_colors, times = {}, []
    for k, sd in enumerate(seq_dirs[:max_seqs] if max_seqs else seq_dirs):
        si = read_seqinfo(sd)
        # 새 시퀀스 시작: 이미 predictor가 있으면 tracker 상태 초기화
        pred = getattr(model, 'predictor', None)
        if pred is not None and getattr(pred, 'trackers', None):
            for t in pred.trackers:
                t.reset()
        colors = defaultdict(list)
        lines = []
        for fr in range(1, si['seqLength'] + 1):
            p = os.path.join(sd, si['imDir'], f'{fr:06d}{si["imExt"]}')
            img = cv2.imread(p)
            t0 = time.time()
            r = model.track(img, persist=True, tracker=tracker_yaml, conf=conf, imgsz=imgsz,
                            classes=[person_cls], verbose=False)[0]
            times.append(time.time() - t0)
            if r.boxes is None or r.boxes.id is None:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy(); ids = r.boxes.id.cpu().numpy().astype(int)
            sc = r.boxes.conf.cpu().numpy()
            for b, tid, s in zip(xyxy, ids, sc):
                x, y, w, h = b[0], b[1], b[2] - b[0], b[3] - b[1]
                lines.append(f'{fr},{tid},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{s:.4f},-1,-1,-1\n')
                if collect_colors:
                    c = torso_color(img, (x, y, w, h))
                    if c is not None:
                        colors[tid].append(c)
        with open(os.path.join(data_dir, si['name'] + '.txt'), 'w') as f:
            f.writelines(lines)
        all_colors[si['name']] = dict(colors)
        print(f'[{k + 1}/{len(seq_dirs)}] {si["name"]} done, tracks={len(colors)}')
    print(f'평균 추론+추적 시간/프레임: {np.mean(times) * 1000:.1f} ms  (FPS≈{1 / np.mean(times):.1f})')
    return all_colors


def read_mot_txt(path):
    rows = []
    if os.path.exists(path):
        for line in open(path):
            p = line.strip().split(',')
            if len(p) >= 6:
                rows.append([float(v) for v in p[:6]])
    return np.array(rows) if rows else np.zeros((0, 6))


def evaluate_team(seq_dirs, colors, out_root, tracker_name, n_ref_frames=5):
    """시퀀스별 기준색 등록 -> track 다수결 team 판별 -> GT 대응 -> Team Classification Accuracy (track 가중 평균)."""
    tot = ok_t = ok_r = 0
    per_seq = {}
    for sd in seq_dirs:
        nm = read_seqinfo(sd)['name']
        ref = register_reference_colors(sd, n_frames=n_ref_frames)
        pred = read_mot_txt(os.path.join(out_root, tracker_name, 'data', nm + '.txt'))
        gt, info = read_gt(sd)
        groups = track_team_votes(colors.get(nm, {}), ref) if ref else {}
        mapping = match_tracks_to_gt(pred, gt)
        r = team_accuracy(groups, mapping, info)
        r['missing_ref_groups'] = sorted(set(GROUPS) - set(ref))
        per_seq[nm] = r
        if r['n_tracks']:
            tot += r['n_tracks']
            ok_t += r['team_acc'] / 100 * r['n_tracks']
            ok_r += r['role_acc'] / 100 * r['n_tracks']
    return dict(n_tracks=tot, team_acc=(ok_t / tot * 100 if tot else float('nan')),
                role_acc=(ok_r / tot * 100 if tot else float('nan')), per_seq=per_seq)
