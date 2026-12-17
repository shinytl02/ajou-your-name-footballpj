"""
c4_guard — YOLO 가중치가 C4 측정에 섞여 들어오는 것을 막는다.

이 프로젝트는 YOLO 를 쓰지 않는다 (README). 그런데 디스크에는 archive 시절의 YOLO
가중치와 그 산출물(`outputs/mot/*_pred.txt` 등)이 그대로 남아 있어서, 경로 하나만
잘못 넘겨도 C4 수치가 YOLO 기반이 된다. 그래서 가중치를 쓰기 전에 **머리(head) 구조**를
열어 보고 RT-DETR 이 아니면 멈춘다.

⚠ 왜 머리로 보는가
   ultralytics 공식 `rtdetr-l.pt` 는 RT-DETR 머리(`RTDETRDecoder`)를 범용
   `DetectionModel` 껍데기에 담아 저장한 구버전 형식이다. 껍데기 클래스 이름으로
   판별하면 진짜 RT-DETR 을 YOLO 로 오판한다. 머리는 속일 수 없다.
     RT-DETR      : head.RTDETRDecoder
     YOLO 검출    : head.Detect / Segment / Pose / OBB
     YOLO 분류    : head.Classify
⚠ torch 없이 동작한다 — .pt 는 zip 이고 안의 data.pkl 에 클래스 경로가 문자열로 들어 있다.

쓰는 법
    from c4_guard import assert_no_yolo
    assert_no_yolo(ball_weights)          # RT-DETR 이 아니면 SystemExit
    model = RTDETR(ball_weights)
"""
from __future__ import annotations

import re
import sys
import zipfile

_RTDETR = (b'RTDETRDecoder',)
_YOLO = (b'head\nDetect\n', b'head\nSegment\n', b'head\nPose\n', b'head\nOBB\n',
         b'head\nClassify\n', b'head\nv10Detect\n', b'head\nWorldDetect\n',
         b'head.Detect', b'head.Classify')


def head_kind(weights_path: str) -> str:
    """'rtdetr' | 'yolo' | 'unknown'"""
    try:
        z = zipfile.ZipFile(weights_path)
    except (zipfile.BadZipFile, FileNotFoundError, IsADirectoryError):
        return 'unknown'
    pk = [n for n in z.namelist() if n.endswith('data.pkl')]
    if not pk:
        return 'unknown'
    b = z.read(pk[0])
    heads = set(re.findall(rb'ultralytics\.nn\.modules\.head\n(\w+)', b))
    if any(h in heads for h in (b'RTDETRDecoder',)) or any(t in b for t in _RTDETR):
        # RT-DETR 머리와 YOLO 머리가 둘 다 있으면 이상한 체크포인트다 → 거부
        if heads - {b'RTDETRDecoder'}:
            return 'unknown'
        return 'rtdetr'
    if heads or any(t in b for t in _YOLO):
        return 'yolo'
    return 'unknown'


def assert_no_yolo(weights_path: str) -> None:
    k = head_kind(weights_path)
    if k == 'rtdetr':
        return
    msg = {'yolo': 'YOLO 가중치다. 이 프로젝트는 YOLO 를 쓰지 않는다.',
           'unknown': '머리 구조를 확인할 수 없다. RT-DETR 인지 보장되지 않으므로 쓰지 않는다.'}[k]
    sys.exit(f'[c4_guard] {weights_path}\n  → {msg}')


if __name__ == '__main__':
    # 디스크의 가중치를 한 번에 점검:  python c4/c4_guard.py <파일들...>
    for p in sys.argv[1:]:
        print(f'{head_kind(p):8s} {p}')
