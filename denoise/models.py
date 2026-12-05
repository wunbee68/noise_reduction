import json
from pathlib import Path

import numpy as np

from .fastenhancer import FastEnhancer


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "submission.json"


def inference_device(requested):
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_enhancer(config_path, threads=2, device="cpu"):
    config_path = config_path.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))

    def locate(key):
        path = config_path.parent / config[key]
        if not path.is_file():
            raise FileNotFoundError(f"Missing local model: {path}")
        return path

    primary = None
    if "mpsenet" in config:
        from .mpsenet.enhance import MPSENet

        device = inference_device(device)
        primary = MPSENet(locate("mpsenet"), locate("mpsenet_settings"), threads, device)
    if "zipenhancer" in config:
        from .zipenhancer.enhance import ZipEnhancer16k

        device = inference_device(device)
        secondary = ZipEnhancer16k(locate("zipenhancer"), locate("zipenhancer_settings"), device)
        mix_key = "zipenhancer_mix"
    elif "fastenhancer" in config:
        secondary = FastEnhancer(locate("fastenhancer"), threads)
        if "refiner" in config:
            secondary = refine(secondary, locate("refiner"), config["refinement_strength"], threads)
        mix_key = "fastenhancer_mix"
    elif primary is not None:
        return primary
    else:
        raise ValueError("Configure at least one local enhancement model")

    if primary is None:
        return secondary
    mix = float(config[mix_key])
    if not 0 <= mix <= 1:
        raise ValueError(f"{mix_key} must be between zero and one")

    def enhance(waveform):
        main = primary(waveform)
        return main + mix * (secondary(waveform) - main)

    return enhance


def refine(first_pass, checkpoint_path, strength, threads):

    import torch

    from .refinement import SpectralRefiner

    torch.set_num_threads(threads)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = SpectralRefiner(checkpoint["channels"]).eval()
    model.load_state_dict(checkpoint["state_dict"])

    @torch.inference_mode()
    def enhance(waveform):
        restored = first_pass(waveform)
        noisy = model.spectrum(torch.from_numpy(np.ascontiguousarray(waveform))[None])
        initial = model.spectrum(torch.from_numpy(restored)[None])
        estimate = model(noisy, initial)
        if strength != 1.0:
            estimate = initial + strength * (estimate - initial)
        return model.restore(estimate, len(waveform))[0].numpy()

    return enhance
