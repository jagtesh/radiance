"""Record host ESRGAN reference pixels using the original checkpoint and Spandrel."""
import argparse
from pathlib import Path

import numpy as np
import torch
from spandrel import ModelLoader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = ModelLoader(device="cpu").load_from_file(args.checkpoint).eval()
    with args.output.open("wb") as f, torch.inference_mode():
        for w, h in ((1, 3), (3, 35)):
            y, x = np.indices((h, w))
            source = np.stack(((37 * x + 11 * y + 7) % 256,
                               (23 * x + 53 * y + 73) % 256,
                               (89 * x + 13 * y + 3) % 256,
                               (61 * x + 71 * y + 19) % 256), -1).astype(np.uint8)
            image = torch.from_numpy(source.astype(np.float32) / 255).permute(2, 0, 1).unsqueeze(0)
            rgb = model(image[:, :3].contiguous())
            alpha = torch.nn.functional.interpolate(image[:, 3:], size=(4 * h, 4 * w), mode="bilinear")
            pixels = torch.cat((rgb, alpha), dim=1)[0].permute(1, 2, 0).numpy()
            f.write(np.clip(255 * pixels, 0, 255).astype(np.uint8).tobytes())


if __name__ == "__main__":
    main()
