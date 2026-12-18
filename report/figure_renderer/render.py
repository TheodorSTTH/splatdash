"""Render the Vizlab take_02 side projection used in the SplatDash report."""

import argparse
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPORT = Path(__file__).resolve().parents[1]
RECORDING = REPORT.parent / "splat-viewer/public/sequence.gsq"


def read_positions():
    """Decode the dense position blocks specific to this take (see stream.py)."""
    frames = []
    with RECORDING.open("rb") as source:
        if struct.unpack("<4sII", source.read(12)) != (b"GSQ1", 15, 71):
            raise ValueError("Expected the 71-frame take_02 recording at 15 fps")
        for tick in range(85, 226, 2):
            size, = struct.unpack("<I", source.read(4))
            message = source.read(size)
            # The reset contains every field. Later messages carry XYZ and rotation.
            flags, mask, count, start = (
                (1, 31, 55693, 0) if tick == 85 else (0, 5, 5721, 49972)
            )
            expected = (b"GSU1", tick, flags, mask, count, start)
            if len(message) != size or struct.unpack_from("<4s5I", message) != expected:
                raise ValueError(f"Unexpected take_02 update at tick {tick}")
            xyz = np.frombuffer(message, "<f4", count * 3, offset=24).reshape(-1, 3)
            frames.append(xyz[-5721:])
    return np.array(frames)


def draw_frame(tick, x, z):
    image = Image.new("RGB", (800, 340), "#102438")
    draw = ImageDraw.Draw(image)
    draw.text((24, 18), f"SPLATDASH    /    TAKE 02                                      TICK {tick:03d}",
              fill="white", font_size=18)
    for cm in range(0, 61, 10):
        u = 70 + cm * 11
        draw.line((u, 65, u, 292), fill="#274056")
        draw.text((u - 18, 300), f"{cm} cm", fill="#acc8dc", font_size=15)

    # Metres to pixels, with the screen Y axis pointing down.
    u = (70 + 1100 * x).astype(int).tolist()
    v = (275 - 1100 * z).astype(int).tolist()
    draw.point(list(zip(u, v)), fill="#60e3ca")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPORT / "report_picture")
    output = parser.parse_args().output_dir
    positions = read_positions()
    delta = positions[-1].mean(0) - positions[0].mean(0)
    distance = np.linalg.norm(delta[:2])
    x = positions[:, :, :2] @ (delta[:2] / distance)
    frames = [
        draw_frame(85 + 2 * i, row - x[0].mean() + 0.08, positions[i, :, 2])
        for i, row in enumerate(x)
    ]

    output.mkdir(parents=True, exist_ok=True)
    # GIF delays are quantised to 10 ms. Three frames span 200 ms at 15 fps.
    delays = ([70, 70, 60] * 24)[:len(frames)]
    gif = output / "take02.gif"
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=delays, loop=0)
    # Use the encoded frame so the still has the same palette as playback.
    with Image.open(gif) as animation:
        animation.seek((155 - 85) // 2)
        animation.save(output / "tick155.png")
    print(f"Rendered {len(frames)} frames in {output}. Horizontal travel: {distance * 100:.1f} cm")


if __name__ == "__main__":
    main()
