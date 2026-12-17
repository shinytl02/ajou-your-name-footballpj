"""
C5 baseline 2단계: 실제 추적 결과(BoT-SORT) 위에서 이름(팀, 등번호) 식별
  - 프레임 step마다 track bbox crop -> 등번호 분류기 -> 인과적 anchor(로스터 제약 + τ_j)
  - 팀은 C3와 같은 색상 기준색으로 '지금까지의 투표'로 정함 (미래 프레임은 안 봄)
  - 평가는 GT 대응(IoU)된 track만, 확정 전 프레임은 Unknown(틀림)
"""
import os
from collections import Counter
import numpy as np
import cv2
import c3_baseline as C
import c5_jersey as J


def _crop(img, box, size=128, min_h=20):
    x, y, w, h = box
    H, W = img.shape[:2]
    x1, y1 = max(0, int(round(x))), max(0, int(round(y)))
    x2, y2 = min(W, int(round(x + w))), min(H, int(round(y + h)))
    if y2 - y1 < min_h or x2 - x1 < 5:
        return None
    return cv2.resize(img[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1]


def collect_track_crops(seq_dir, pred, step=10):
    """{tid: [dict(frame, crop, color)]} (프레임 순서). crop은 RGB 128x128."""
    si = C.read_seqinfo(seq_dir)
    out = {}
    frames = sorted({int(f) for f in pred[:, 0] if int(f) % step == 0}) if len(pred) else []
    for f in frames:
        img = cv2.imread(os.path.join(seq_dir, si['imDir'], f'{f:06d}{si["imExt"]}'))
        if img is None:
            continue
        for row in pred[pred[:, 0] == f]:
            crop = _crop(img, row[2:6])
            if crop is None:
                continue
            out.setdefault(int(row[1]), []).append(dict(frame=f, crop=crop, color=C.torso_color(img, row[2:6])))
    return out


def identify_track(items, probs, ref, roster, tau):
    """인과적으로 프레임마다의 출력을 만든다. 반환 [None | (team, number)] (items와 같은 길이)"""
    votes, anchored, out = Counter(), None, []
    for it, p in zip(items, probs):
        if it['color'] is not None and ref:
            votes[C.classify_color(it['color'], ref)] += 1
        if anchored is None and votes:
            team = votes.most_common(1)[0][0].split('_')[0]
            if team in roster and roster[team]:
                cand = sorted(roster[team]) + [J.NV]
                c = cand[int(np.argmax(p[cand]))]
                if c != J.NV and p[c] >= tau:
                    anchored = (team, c)
        out.append(anchored)
    return out


def run_identification(seq_dirs, tracker_root, tracker_name, predict_fn, tau, step=10, n_ref_frames=5, verbose=True):
    tot = Counter(); per_seq = {}
    for k, sd in enumerate(seq_dirs, 1):
        si = C.read_seqinfo(sd); name = si['name']
        pred = C.read_mot_txt(os.path.join(tracker_root, tracker_name, 'data', name + '.txt'))
        gt, info = C.read_gt(sd)
        mapping = C.match_tracks_to_gt(pred, gt)
        ref = C.register_reference_colors(sd, n_frames=n_ref_frames)
        roster = J.roster_from_gameinfo(sd)
        tr = collect_track_crops(sd, pred, step)
        flat = [(tid, it) for tid, its in tr.items() for it in its]
        probs_all = predict_fn(np.stack([it['crop'] for _, it in flat])) if flat else np.zeros((0, J.N_CLASSES))
        pos = 0; s = Counter()
        for tid, its in tr.items():
            P = probs_all[pos:pos + len(its)]; pos += len(its)
            names = identify_track(its, P, ref, roster, tau)
            g = mapping.get(tid)
            m = info.get(g) if g is not None else None
            if m is None or m['jersey'] is None or m['team'] not in ('left', 'right'):
                s['frames_unmapped_or_unknown_gt'] += len(its)
                s['named_frames_unmapped_or_unknown_gt'] += sum(n is not None for n in names)
                continue
            gt_name = (m['team'], m['jersey'])
            s['tracks'] += 1; s['frames'] += len(its)
            s['number_frames_correct'] += int((P.argmax(1) == m['jersey']).sum())     # 로스터/τ 없이 crop 단위 숫자 정확도
            nf = sum(n is not None for n in names)
            s['frames_named'] += nf; s['frames_correct'] += sum(n == gt_name for n in names)
            s['frames_number_only_correct'] += sum(n is not None and n[1] == m['jersey'] for n in names)
            fin = names[-1]
            if fin is not None:
                s['tracks_named'] += 1; s['tracks_correct'] += int(fin == gt_name)
        per_seq[name] = dict(s); tot.update(s)
        if verbose and k % 10 == 0:
            print(f'  {k}/{len(seq_dirs)} 시퀀스 완료')
    pct = lambda a, b: round(100 * a / b, 2) if b else None
    summary = dict(tau=tau, tracks=tot['tracks'], frames=tot['frames'],
                   jersey_number_acc_crop=pct(tot['number_frames_correct'], tot['frames']),
                   frame_name_acc=pct(tot['frames_correct'], tot['frames']),
                   frame_coverage=pct(tot['frames_named'], tot['frames']),
                   frame_number_only_acc=pct(tot['frames_number_only_correct'], tot['frames']),
                   track_name_acc=pct(tot['tracks_correct'], tot['tracks']),
                   track_coverage=pct(tot['tracks_named'], tot['tracks']),
                   track_precision=pct(tot['tracks_correct'], tot['tracks_named']),
                   named_frames_on_unmatched_tracks=tot['named_frames_unmapped_or_unknown_gt'],
                   frames_on_unmatched_tracks=tot['frames_unmapped_or_unknown_gt'])
    return summary, per_seq
