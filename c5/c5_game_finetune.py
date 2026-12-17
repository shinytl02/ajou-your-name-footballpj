# 게임 영상으로 등번호 읽기(PARSeq) 추가 학습 — 게임 데모 전용 (2026-11-16)
# 왜: 게임 녹화(Football League 26, Leipzig vs Liverpool Red)에서 지금 모델은 크롭 48장 중 약 36장을 맞게 읽지만,
#     빨간 유니폼 18 을 10 으로 확신도 0.9~1.0 으로 계속 틀린다 (게임 글씨체). 게임 화면에 맞게 조금 더 학습한다.
# 원칙: 여기서 학습한 가중치는 게임 데모에만 쓴다 (WHO_PARSEQ_FT 로 그때만 켬). 발표용 SoccerNet 숫자는 원래 모델 그대로.
# 라벨: 트랙 단위. 셀 2 가 트랙마다 크롭 8장을 한 줄로 모은 대조 시트를 만들면, 사람이 (또는 Claude 가 시트 이미지를 보고)
#       트랙마다 번호 하나를 적는다. 한 트랙에 다른 선수가 섞였거나 번호가 안 보이면 'x' (그 트랙은 학습에서 뺌)
# 검증: 영상 앞 70% 프레임의 크롭으로 학습, 뒤 30% 로 읽기 정확도 (같은 경기라 '게임 화면 적응' 정도를 보는 숫자)
# 결과 (11/16, 게임 녹화 Leipzig vs Liverpool Red 전반 3분 22초, 트랙 라벨 36개 = 크롭 학습 1276 · 검증 508)
#   크롭 읽기 정확도 (뒤 30%): 학습 전 53.5% → 에폭 6 82.3%
#   파이프라인 전체 (뒤 30%, 라벨 붙은 트랙의 선수 프레임 10707): 이름 뜸 64.5 → 83.0%, 맞는 이름 54.2 → 82.9%,
#   띄운 이름 중 맞음 84.0 → 99.8%
#   한계: 같은 경기 · 같은 선수 · 같은 유니폼 안에서 앞뒤로 나눈 검증이라 실제보다 좋게 나온다. 라벨도 학습 · 평가에 같은 것을 씀.
#   다른 경기 녹화로 다시 재야 일반화 정도를 말할 수 있다. 발표용 SoccerNet 숫자에는 이 가중치를 쓰지 않는다
#   실제 중계(SoccerNet)에 그대로 쓰면 (추적 고정 재생, 지금 모델 대비): TUNE 14 정확도 +1.3 [−1.3, +3.5] · 정밀도 −2.8 [−5.9, +0.8],
#   평가용 29 정확도 +0.6 [−0.8, +2.1] · 정밀도 −0.2 [−1.6, +1.0] → TUNE 정밀도 조건(−1%p 이내) 미달로 기본값에는 안 씀.
#   실제 중계 성능은 무너지지 않음 (재생 기준 지금 모델: 평가용 29 51.6 · 91.1, 전체 실행 51.7 · 90.5 와 맞음)
# 이 파일은 함수만. Colab 셀은 c5/c5_game_finetune_colab.py
import os, sys, json, subprocess
from collections import Counter, defaultdict
import numpy as np

TORSO = (slice(19, 75), slice(19, 109))          # identity.models.TORSO 와 같음 (128×128 크롭의 등 부분)


def track_crops(video, frames_jsonl, step=3, min_h=40):
    """frames.jsonl 의 트랙 박스로 step 프레임마다 선수 크롭(128×128 RGB). 반환 crops[N,128,128,3], meta [(tid, frame, team)]"""
    import cv2
    want = defaultdict(list)
    for line in open(frames_jsonl, encoding='utf-8'):
        r = json.loads(line); f = int(r['frame_num'])
        if f % step:
            continue
        for t in r.get('tracks', []):
            x1, y1, x2, y2 = t['bbox']
            if y2 - y1 >= min_h:
                want[f].append((int(t['track_id']), (x1, y1, x2, y2), t.get('team_color')))
    cap = cv2.VideoCapture(video); f = 0; crops, meta = [], []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        f += 1
        for tid, (x1, y1, x2, y2), team in want.get(f, []):
            H, W = img.shape[:2]
            c = img[max(0, int(y1)):min(H, int(y2)), max(0, int(x1)):min(W, int(x2))]
            if c.size:
                crops.append(cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2RGB), (128, 128), interpolation=cv2.INTER_AREA)); meta.append((tid, f, team))
    return np.array(crops, np.uint8).reshape(-1, 128, 128, 3), meta


def read_with(model, tf, crops):
    """identity.models.Models.read 와 같은 계산을 주어진 PARSeq 로 (학습 전후 비교용)"""
    import torch
    from PIL import Image
    out_l, out_c = [], []
    dev = next(model.parameters()).device
    for i in range(0, len(crops), 256):
        with torch.no_grad():
            xb = torch.stack([tf(Image.fromarray(np.ascontiguousarray(c[TORSO[0], TORSO[1]]))) for c in crops[i:i + 256]]).to(dev)
            p = model(xb)[:, :3, :11].softmax(-1)
            lab, cf = model.tokenizer.decode(p)
        out_l += list(lab); out_c += [float(np.prod(c.detach().cpu().numpy()[:-1])) if len(c) > 1 else 0.0 for c in cf]
    return out_l, np.array(out_c, np.float32)


def make_sheets(crops, meta, reads, keep, out_dir, per_sheet=10, per_row=8, min_crops=3):
    """트랙마다 판독 가능한 크롭(keep) 중 고르게 per_row 장을 한 줄로. 왼쪽에 트랙 번호 · 팀 · 크롭 수 · 지금 모델이 많이 읽은 값.
    반환 [트랙 번호 ...] (시트에 실린 순서)"""
    import cv2
    by = defaultdict(list)
    for i in np.where(keep)[0]:
        by[meta[i][0]].append(i)
    tids = sorted((t for t, v in by.items() if len(v) >= min_crops), key=lambda t: -len(by[t]))
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        if f.startswith('sheet_'):
            os.remove(os.path.join(out_dir, f))
    S = 96
    for k in range(0, len(tids), per_sheet):
        rows = []
        for t in tids[k:k + per_sheet]:
            idx = by[t]; pick = [idx[int(j)] for j in np.linspace(0, len(idx) - 1, min(per_row, len(idx)))]
            team = Counter(meta[i][2] for i in idx).most_common(1)[0][0]
            top = ' '.join(f'{a}:{b}' for a, b in Counter(reads[i] for i in idx).most_common(2))
            lab = np.full((S, 170, 3), 30, np.uint8)
            cv2.putText(lab, f'T{t}', (6, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(lab, f'{team} n={len(idx)}', (6, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            cv2.putText(lab, top, (6, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            tiles = [cv2.cvtColor(cv2.resize(crops[i], (S, S)), cv2.COLOR_RGB2BGR) for i in pick]
            tiles += [np.zeros((S, S, 3), np.uint8)] * (per_row - len(tiles))
            rows.append(np.hstack([lab] + tiles))
        cv2.imwrite(os.path.join(out_dir, f'sheet_{k // per_sheet + 1:02d}.jpg'), np.vstack(rows))
    return tids


def split_labeled(meta, keep, labels, frac=0.7):
    """라벨이 붙은 트랙의 판독 가능 크롭을 시간으로 나눔 (앞 frac = 학습, 뒤 = 검증). labels {트랙: '18' | 'x'}"""
    fmax = max(m[1] for m in meta) if meta else 0; cut = frac * fmax
    tr, va = [], []
    for i in np.where(keep)[0]:
        lab = labels.get(meta[i][0]) or labels.get(str(meta[i][0]))
        if lab is None or str(lab).lower() == 'x':
            continue
        (tr if meta[i][1] <= cut else va).append((i, str(lab)))
    return tr, va
