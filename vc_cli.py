"""Chatterbox 变声 CLI。

推理质量参数只在这里覆盖，**不改 chatterbox 包里的公共代码** —— 同一份 flow/CFM
也被 TTS 用，直接改默认值会把 TTS 一起带偏。每单仍然重新加载模型（维持原行为）。
"""

import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse

import torch
import torchaudio as ta

from chatterbox.models.s3gen.configs import CFM_PARAMS
from chatterbox.models.s3gen.flow_matching import CausalConditionalCFM
from chatterbox.vc import ChatterboxVC

# 变声专用参数。环境变量留着做 A/B，不改代码就能试别的组合。
# - steps 10 -> 20：多一半的 Euler 步，瞬态/尾音更稳，代价约 2x 推理时间；
# - cfg 0.7 -> 0.9：更贴目标音色，过高会损失自然度；
# - temperature 1.0 -> 0.8：少一点随机噪声，降低电音感。
VC_N_TIMESTEPS = int(os.getenv("CHATTERBOX_VC_STEPS", "20"))
VC_CFG_RATE = float(os.getenv("CHATTERBOX_VC_CFG_RATE", "0.9"))
VC_TEMPERATURE = float(os.getenv("CHATTERBOX_VC_TEMPERATURE", "0.8"))


def _apply_vc_params():
    """在模型构造前注入变声参数，且只作用于 VC 的 CFM decoder。"""
    # CausalConditionalCFM.__init__ 会读 CFM_PARAMS.inference_cfg_rate，
    # 必须在 from_pretrained 之前改。
    CFM_PARAMS.inference_cfg_rate = VC_CFG_RATE

    # n_timesteps / temperature 在 flow.py 里是硬编码的 10 / 1.0，没有参数入口。
    # 这里包一层 forward 覆盖掉，不动模型源码，也不影响同进程里的其他调用方式。
    original_forward = CausalConditionalCFM.forward
    if getattr(original_forward, "_vc_params_applied", False):
        return

    @torch.inference_mode()
    def _vc_forward(self, mu, mask, n_timesteps, temperature=1.0, spks=None, cond=None):
        return original_forward(
            self, mu, mask, VC_N_TIMESTEPS,
            temperature=VC_TEMPERATURE, spks=spks, cond=cond,
        )

    _vc_forward._vc_params_applied = True
    CausalConditionalCFM.forward = _vc_forward


# Automatically detect the best available device
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src_audio", type=str, required=True)
    parser.add_argument("--target_audio", type=str, required=True)
    parser.add_argument("--result_audio", type=str, required=True)

    args = parser.parse_args()

    _apply_vc_params()
    print(
        f"[ChatterboxVC] steps={VC_N_TIMESTEPS} "
        f"cfg={VC_CFG_RATE} temperature={VC_TEMPERATURE}"
    )

    model = ChatterboxVC.from_pretrained(device)
    wav = model.generate(
        audio=args.src_audio,
        target_voice_path=args.target_audio,
    )
    ta.save(args.result_audio, wav, model.sr)
