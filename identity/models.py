"""
identity.models — C5 모델 두 개를 불러온다 (torch 는 여기서만 import → 엔진 로직은 torch 없이 테스트 가능)

  판독 가능성: ResNet34, sigmoid 출력 1개 (Koshkina et al. CVPRW 2024 · 하키 가중치)
  PARSeq     : 저자 저장소 strhub 의 PARSeq + GSR 학습 경기로 미세조정한 state_dict

입력 규약 (평가 때와 같게 맞춘다 — c5_export_crops / c5_koshkina_zeroshot)
  crop128 : 선수 박스 전신을 128×128 로 줄인 RGB uint8 (cv2.INTER_AREA)
  판독    : crop128 → 256×256 bilinear → ImageNet 정규화
  PARSeq  : crop128[19:75, 19:109] (높이 15~58% · 너비 15~85%) → 32×128 bicubic → 0.5/0.5 정규화
"""
from __future__ import annotations
import os
import sys
import numpy as np

TORSO = (slice(19, 75), slice(19, 109))


class Models:
    def __init__(self, legibility_path, parseq_hparams_ckpt, parseq_state=None, strhub_root=None, device=None):
        import torch
        from torch import nn
        from torchvision import models, transforms as T
        self.torch = torch
        self.dev = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # ① 판독 가능성 — 저자 networks.LegibilityClassifier34 와 같은 모양 (state_dict 키가 model_ft.* 로 맞는다)
        class LegibilityClassifier34(nn.Module):
            def __init__(self):
                super().__init__()
                self.model_ft = models.resnet34(weights=None)
                self.model_ft.fc = nn.Linear(self.model_ft.fc.in_features, 1)

            def forward(self, x):
                return torch.sigmoid(self.model_ft(x))

        self.leg = LegibilityClassifier34()
        self.leg.load_state_dict(torch.load(legibility_path, map_location='cpu', weights_only=False))
        self.leg = self.leg.to(self.dev).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)

        # ② PARSeq — 저자 코드는 Lightning 1.x 기준. 2.x 에서 사라진 이름을 채우고 torch.load 로 직접 연다
        if strhub_root and strhub_root not in sys.path:
            sys.path.insert(0, strhub_root)
        import pytorch_lightning.utilities.types as plt_types
        for n in ('EPOCH_OUTPUT', 'EVAL_DATALOADERS', 'TRAIN_DATALOADERS'):
            if not hasattr(plt_types, n):
                setattr(plt_types, n, list)
        from strhub.models.parseq.system import PARSeq
        ck = torch.load(parseq_hparams_ckpt, map_location='cpu', weights_only=False)
        hp = dict(ck['hyper_parameters'])
        self.str = PARSeq(**hp)
        sd = torch.load(parseq_state, map_location='cpu', weights_only=False) if parseq_state else ck['state_dict']
        res = self.str.load_state_dict(sd, strict=False)
        if res.missing_keys:
            raise RuntimeError(f'PARSeq 가중치 키가 빠졌다: {res.missing_keys[:5]}')
        self.str = self.str.eval().to(self.dev)
        img = tuple(int(v) for v in hp['img_size'])
        self.tf = T.Compose([T.Resize(img, T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(0.5, 0.5)])

    def legibility(self, crops128):
        """[N,128,128,3] RGB uint8 → [N] 확률"""
        torch = self.torch
        if len(crops128) == 0:
            return np.zeros(0, np.float32)
        with torch.no_grad():
            xb = torch.from_numpy(np.ascontiguousarray(crops128)).to(self.dev).permute(0, 3, 1, 2).float() / 255.
            xb = torch.nn.functional.interpolate(xb, size=(256, 256), mode='bilinear', align_corners=False)
            return self.leg((xb - self.mean) / self.std).float().reshape(-1).cpu().numpy()

    def read(self, crops128):
        """[N,128,128,3] → (문자열 목록, 확신도 목록). 확신도 = 끝 토큰을 뺀 글자 확률의 곱 (저자 helpers 와 같게)"""
        torch = self.torch
        from PIL import Image
        if len(crops128) == 0:
            return [], np.zeros(0, np.float32)
        with torch.no_grad():
            xb = torch.stack([self.tf(Image.fromarray(np.ascontiguousarray(c[TORSO[0], TORSO[1]]))) for c in crops128]).to(self.dev)
            p = self.str(xb)[:, :3, :11].softmax(-1)          # 앞 3자리 × (끝 + 숫자 10)
            lab, cf = self.str.tokenizer.decode(p)
        conf = [float(np.prod(c.detach().cpu().numpy()[:-1])) if len(c) > 1 else 0.0 for c in cf]
        return list(lab), np.array(conf, np.float32)


def from_env():
    """경로는 환경변수로 받는다 — 가중치는 저장소에 올리지 않는다 (README '올리지 않는 것')"""
    need = {k: os.environ.get(k) for k in ('WHO_LEGIBILITY', 'WHO_PARSEQ_CKPT')}
    miss = [k for k, v in need.items() if not v]
    if miss:
        raise RuntimeError('환경변수 필요: ' + ', '.join(miss) +
                           '  (WHO_LEGIBILITY=판독 ResNet34 .pth, WHO_PARSEQ_CKPT=하키 PARSeq .ckpt, '
                           'WHO_PARSEQ_FT=미세조정 state_dict, WHO_STRHUB=<jersey-number-pipeline>/str/parseq)')
    return Models(need['WHO_LEGIBILITY'], need['WHO_PARSEQ_CKPT'], os.environ.get('WHO_PARSEQ_FT'),
                  os.environ.get('WHO_STRHUB'))
