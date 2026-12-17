"""
C5 baseline 1단계: 등번호 분류기 (0~99 + Not-visible = 101 클래스)
  - 학습 데이터: train.zip의 선수/GK bbox 전신 crop (N프레임마다), 라벨 = gameinfo의 등번호
  - Not-visible(100) = gameinfo에 등번호가 적혀 있지 않은 tracklet의 crop (근사 라벨)
  - 입력 128x128 전신 crop. 좌우반전 증강은 쓰지 않음 (숫자가 뒤집힘)
"""
import os, random
import numpy as np
import cv2
import c3_baseline as C

NV = 100          # Not-visible 클래스 id
N_CLASSES = 101


def extract_crops(seq_dirs, out_path=None, step=10, size=128, min_h=20):
    """반환 dict(X uint8 [N,size,size,3] RGB, y int16, seq 문자열 배열, tid, frame, team 문자열, role 문자열)"""
    X, y, seqs, tids, frames, teams, roles = [], [], [], [], [], [], []
    for sd in seq_dirs:
        si = C.read_seqinfo(sd)
        gt, info = C.read_gt(sd)                       # 선수+GK만
        if len(gt) == 0:
            continue
        by_frame = {}
        for fr, tid, x, y_, w, h in gt:
            by_frame.setdefault(int(fr), []).append((int(tid), x, y_, w, h))
        for fr in sorted(by_frame):
            if fr % step != 0:          # step프레임마다 (10, 20, 30, ...)
                continue
            img = cv2.imread(os.path.join(sd, si['imDir'], f'{fr:06d}{si["imExt"]}'))
            if img is None:
                continue
            H, W = img.shape[:2]
            for tid, x, y_, w, h in by_frame[fr]:
                x1, y1 = max(0, int(round(x))), max(0, int(round(y_)))
                x2, y2 = min(W, int(round(x + w))), min(H, int(round(y_ + h)))
                if y2 - y1 < min_h or x2 - x1 < 5:
                    continue
                crop = cv2.resize(img[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA)
                m = info[tid]
                X.append(crop[:, :, ::-1])             # BGR -> RGB
                y.append(m['jersey'] if m['jersey'] is not None else NV)
                seqs.append(si['name']); tids.append(tid); frames.append(fr)
                teams.append(m['team'] or ''); roles.append(m['role'])
    out = dict(X=np.stack(X) if X else np.zeros((0, size, size, 3), np.uint8),
               y=np.array(y, dtype=np.int16), seq=np.array(seqs), tid=np.array(tids, dtype=np.int32),
               frame=np.array(frames, dtype=np.int32), team=np.array(teams), role=np.array(roles))
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        np.savez(out_path, **out)
    return out


def extract_zip_subset(zip_path, out_dir, step=10):
    """train.zip에서 라벨 파일 + step프레임마다 한 장만 풀어서 시간/용량을 줄인다. 시퀀스 폴더 목록을 반환."""
    import zipfile, glob, re
    keep_names = ('gameinfo.ini', 'seqinfo.ini', 'gt.txt')
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        members = []
        for n in z.namelist():
            if n.endswith('/'):
                continue
            base = os.path.basename(n)
            if base in keep_names:
                members.append(n)
            else:
                m = re.fullmatch(r'(\d+)\.(jpg|jpeg|png)', base, flags=re.I)
                if m and int(m.group(1)) % step == 0:
                    members.append(n)
        for n in members:
            if not os.path.exists(os.path.join(out_dir, n)):
                z.extract(n, out_dir)
    return sorted({os.path.dirname(p) for p in glob.glob(os.path.join(out_dir, '**', 'gameinfo.ini'), recursive=True)})


def split_by_sequence(seq_array, val_frac=0.15, seed=0):
    names = sorted(set(seq_array.tolist()))
    rng = random.Random(seed); rng.shuffle(names)
    nval = max(1, int(round(len(names) * val_frac)))
    val = set(names[:nval])
    return np.array([s in val for s in seq_array]), sorted(val)


def class_report(y_true, y_pred):
    """전체 정확도 / 숫자 프레임 정확도 / Not-visible 재현율"""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    num = y_true != NV
    r = dict(acc=float((y_true == y_pred).mean() * 100),
             number_acc=float((y_true[num] == y_pred[num]).mean() * 100) if num.any() else None,
             nv_recall=float((y_pred[~num] == NV).mean() * 100) if (~num).any() else None,
             n=int(len(y_true)), n_number=int(num.sum()), n_nv=int((~num).sum()))
    return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}


# ---------------------------------------------------------------- 학습 (GPU 필요)
def train_jersey(data, val_mask, save_path, epochs=15, bs=256, lr=1e-4, nv_cap_frac=0.2, seed=0, log=print):
    import torch, torch.nn as nn, torchvision
    torch.manual_seed(seed); np.random.seed(seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    X, y = data['X'], data['y'].astype(np.int64)
    tr_idx = np.where(~val_mask)[0]; va_idx = np.where(val_mask)[0]
    # Not-visible이 너무 많으면 학습에서만 일부 덜어냄 (val은 그대로)
    nv_idx = tr_idx[y[tr_idx] == NV]; num_idx = tr_idx[y[tr_idx] != NV]
    cap = int(len(num_idx) * nv_cap_frac / (1 - nv_cap_frac))
    if len(nv_idx) > cap:
        nv_idx = np.random.choice(nv_idx, cap, replace=False)
    tr_idx = np.concatenate([num_idx, nv_idx])
    present = sorted(set(y[tr_idx].tolist()))
    log(f'학습 {len(tr_idx)} (숫자 {len(num_idx)} / NV {len(nv_idx)}), 검증 {len(va_idx)}, 학습에 나온 클래스 {len(present)}개')
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(512, N_CLASSES)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    Xt = torch.from_numpy(X)                       # uint8 [N,H,W,3] (CPU)
    yt = torch.from_numpy(y)

    def prep(idx, train):
        xb = Xt[idx].to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        if train:                                  # 밝기/대비 + 작은 이동 (좌우반전 없음)
            b = xb.shape[0]
            xb = xb * (1 + 0.3 * (torch.rand(b, 1, 1, 1, device=dev) - 0.5)) + 0.15 * (torch.rand(b, 1, 1, 1, device=dev) - 0.5)
            pad = 8
            xp = torch.nn.functional.pad(xb, (pad, pad, pad, pad), mode='replicate')
            dx, dy = np.random.randint(0, 2 * pad + 1, 2)
            xb = xp[:, :, dy:dy + xb.shape[2], dx:dx + xb.shape[3]]
            xb = xb.clamp(0, 1)
        return (xb - mean) / std

    def predict(idx):
        model.eval(); out = []
        with torch.no_grad(), torch.autocast(device_type=dev, enabled=(dev == 'cuda')):
            for i in range(0, len(idx), 512):
                out.append(model(prep(idx[i:i + 512], False)).float().softmax(1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, N_CLASSES))

    best = -1; scaler = torch.amp.GradScaler(enabled=(dev == 'cuda'))
    for ep in range(1, epochs + 1):
        model.train(); perm = np.random.permutation(tr_idx); tot, n = 0.0, 0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            xb = prep(idx, True); yb = yt[idx].to(dev)
            with torch.autocast(device_type=dev, enabled=(dev == 'cuda')):
                loss = nn.functional.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if not np.isfinite(loss.item()):
                raise RuntimeError('loss가 NaN/inf 입니다. 학습을 멈춥니다.')
            tot += loss.item() * len(idx); n += len(idx)
        sched.step()
        P = predict(va_idx); rep = class_report(y[va_idx], P.argmax(1))
        log(f'epoch {ep:02d} loss {tot / n:.3f} | val acc {rep["acc"]} number_acc {rep["number_acc"]} nv_recall {rep["nv_recall"]}')
        score = rep['number_acc'] if rep['number_acc'] is not None else rep['acc']
        if score > best:
            best = score
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save({'state_dict': model.state_dict(), 'n_classes': N_CLASSES, 'nv': NV, 'epoch': ep, 'val': rep}, save_path)
    ck = torch.load(save_path, map_location=dev, weights_only=False)
    model.load_state_dict(ck['state_dict'])
    return model, ck['val'], predict


# ---------------------------------------------------------------- 인과적 anchor 규칙 (τ_j) 시뮬레이션
def roster_from_gameinfo(seq_dir):
    """시퀀스의 로스터 {'left': {번호...}, 'right': {번호...}} (GT gameinfo 기준, 팀별)"""
    r = {'left': set(), 'right': set()}
    for v in C.parse_gameinfo(seq_dir).values():
        if v['role'] in ('player', 'goalkeeper') and v['jersey'] is not None and v['team'] in r:
            r[v['team']].add(v['jersey'])
    return r


def anchor_track(probs_seq, allowed, tau):
    """
    프레임 순서대로(인과적으로) 보다가, 로스터 안의 번호가 NV보다 우세하고 확률 >= tau 인 첫 프레임에서 번호를 확정.
    반환 (번호, 확정 시점 인덱스) 없으면 (None, None). 한번 확정하면 되돌리지 않는다.
    """
    cand = sorted(allowed) + [NV]
    for i, p in enumerate(probs_seq):
        j = int(np.argmax(p[cand])); c = cand[j]
        if c != NV and p[c] >= tau:
            return c, i
    return None, None


def simulate_anchor(meta, probs, rosters, tau):
    """
    meta: dict(seq, tid, frame, team, y, role) 배열들(길이 N), probs: [N,101], rosters: {seq: roster}
    정답 (팀, 등번호)를 아는 tracklet만 평가. 확정 전 프레임 = Unknown(틀림으로 계산).
    """
    seq, tid, fr, team, y = (np.asarray(meta[k]) for k in ('seq', 'tid', 'frame', 'team', 'y'))
    keys = {}
    for i in range(len(y)):
        keys.setdefault((seq[i], int(tid[i])), []).append(i)
    n_tr = n_anch = n_ok = n_fr = n_fr_named = n_fr_ok = 0
    for (s, t), ids in keys.items():
        ids = sorted(ids, key=lambda i: fr[i])
        known = y[ids] != NV
        if not known.any():                       # 정답 번호를 모르는 tracklet은 평가 제외
            continue
        gt_num = int(y[ids][known][0]); tm = team[ids[0]]
        if tm not in ('left', 'right'):
            continue
        n_tr += 1; n_fr += len(ids)
        num, k = anchor_track(probs[ids], rosters[s][tm], tau)
        if num is None:
            continue
        n_anch += 1; n_fr_named += len(ids) - k
        if num == gt_num:
            n_ok += 1; n_fr_ok += len(ids) - k
    pct = lambda a, b: round(100 * a / b, 2) if b else None
    return dict(tau=tau, tracks=n_tr, track_coverage=pct(n_anch, n_tr), track_precision=pct(n_ok, n_anch),
                track_acc=pct(n_ok, n_tr), frame_name_acc=pct(n_fr_ok, n_fr), frame_coverage=pct(n_fr_named, n_fr),
                wrong_anchor_rate=pct(n_anch - n_ok, n_anch))


def sweep_tau(meta, probs, rosters, taus=(0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99)):
    rows = [simulate_anchor(meta, probs, rosters, t) for t in taus]
    best = max(rows, key=lambda r: (r['frame_name_acc'] or -1, -r['tau']))
    return best, rows


# ---------------------------------------------------------------- 추론용 로더 (GPU/CPU)
def load_predictor(path):
    """저장된 등번호 분류기를 불러와 predict_crops(X uint8 [N,128,128,3] RGB) -> 확률 [N,101] 함수를 돌려준다."""
    import torch, torch.nn as nn, torchvision
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = torchvision.models.resnet18(weights=None); m.fc = nn.Linear(512, N_CLASSES)
    ck = torch.load(path, map_location=dev, weights_only=False)
    m.load_state_dict(ck['state_dict']); m = m.to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def predict_crops(X, bs=512):
        out = []
        with torch.no_grad(), torch.autocast(device_type=dev, enabled=(dev == 'cuda')):
            for i in range(0, len(X), bs):
                xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).to(dev).permute(0, 3, 1, 2).float() / 255.0
                out.append(m((xb - mean) / std).float().softmax(1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, N_CLASSES), np.float32)
    return predict_crops
