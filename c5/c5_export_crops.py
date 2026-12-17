"""
c5_export_crops — Mac 에서 C5 학습·평가용 크롭만 잘라 작게 묶는다 (드라이브에 GSR 원본이 없을 때)

왜 필요한가
  Colab 에서 GSR 원본(59GB)을 읽으려면 드라이브에 올려야 하는데 현실적이지 않다.
  C5 는 선수 박스 크롭만 있으면 되므로, Mac 에서 `c5_jersey.extract_crops` 와 **같은 규칙**으로
  자른 뒤 JPEG(q95) 로 시퀀스마다 zip 하나씩 만든다. 수백 MB 수준이라 드라이브에 올릴 수 있다.

출력  <out>/<split>/<SNGS-xxx>.zip  =  meta.json + 000000.jpg, 000001.jpg, ...
      이미 있는 zip 은 건너뛴다 → 여러 번 나눠 돌려도 이어서 만든다.
⚠ JPEG 재압축(q95)이 한 번 들어간다. 크롭 정확도에 주는 영향은 작지만 0 은 아니다.

    python c5/c5_export_crops.py --data <gamestate-2025> --out <폴더> --split train --step 25 --seqs SNGS-021 ...
"""
from __future__ import annotations
import argparse, glob, io, json, os, sys, time, zipfile
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
for d in ('c3', 'c4', 'c5'):
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), d))
import c4_gsr                      # noqa: E402
c4_gsr.install()
import c5_jersey as J              # noqa: E402

KEYS = ('y', 'seq', 'tid', 'frame', 'team', 'role')


def export_seq(sd, dst, step):
    d = J.extract_crops([sd], step=step)
    tmp = dst + '.part'
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_STORED) as z:          # JPEG 은 이미 압축돼 있다
        meta = {k: [v.item() if hasattr(v, 'item') else v for v in d[k].tolist()] for k in KEYS}
        meta['step'] = step
        z.writestr('meta.json', json.dumps(meta, ensure_ascii=False))
        for i, rgb in enumerate(d['X']):
            ok, buf = cv2.imencode('.jpg', rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            z.writestr(f'{i:06d}.jpg', buf.tobytes())
    os.replace(tmp, dst)
    return len(d['y'])


def load_zip(path):
    """Colab 쪽 로더와 같은 형식 — 여기서 왕복 검사용"""
    import numpy as np
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read('meta.json'))
        n = len(meta['y'])
        X = np.stack([cv2.imdecode(np.frombuffer(z.read(f'{i:06d}.jpg'), np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
                      for i in range(n)]) if n else np.zeros((0, 128, 128, 3), np.uint8)
    return X, meta


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--split', required=True); ap.add_argument('--step', type=int, required=True)
    ap.add_argument('--seqs', nargs='+', required=True)
    ap.add_argument('--budget', type=float, default=150, help='이 초가 지나면 다음 시퀀스를 시작하지 않는다')
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, a.split), exist_ok=True)
    t0 = time.time(); done = skipped = 0
    for s in a.seqs:
        dst = os.path.join(a.out, a.split, f'{s}.zip')
        if os.path.isfile(dst):
            skipped += 1; continue
        if time.time() - t0 > a.budget:
            break
        hits = glob.glob(os.path.join(a.data, '*', s))
        if not hits:
            print('없음', s); continue
        n = export_seq(hits[0], dst, a.step); done += 1
        print(f'{s}: {n} crops ({time.time() - t0:.0f}s)', flush=True)
    left = sum(1 for s in a.seqs if not os.path.isfile(os.path.join(a.out, a.split, f'{s}.zip')))
    print(f'[{a.split}] 이번 {done} · 기존 {skipped} · 남은 {left}')
