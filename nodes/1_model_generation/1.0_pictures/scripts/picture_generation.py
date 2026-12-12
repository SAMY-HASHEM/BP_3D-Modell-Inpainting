"""Node 1.0 pictures: picture generation: a picture and a command in, the picture made from them out.

    python nodes/1_model_generation/1.0_pictures/scripts/picture_generation.py in.png "the command" out.png
    python nodes/1_model_generation/1.0_pictures/scripts/picture_generation.py in.png "the command" out.png --reference ref.png --seed 2

    from picture_generation import generate
    picture = generate(picture, "the command", reference=None, seed=1)

The local picture AI (Qwen-Image-Edit 2511 in ComfyUI, model/comfyui) follows the command on the picture; a reference
picture, when given, is what it copies a design from. The picture is cut to its figure's shape before (the AI paints
about one megapixel in the shape it gets) and brought to 2048 x 2048 after (Real-ESRGAN, model/RealESRGAN_x4plus.pth).
The work is in slicer_pictures.edit (next to this file); ComfyUI is started and stopped by picture_from_prompt.py.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import slicer_pictures  # noqa: E402


def generate(picture, command, reference=None, seed=1):
    """The picture made from `picture` by `command` (PIL pictures in and out, 2048 x 2048)."""
    return slicer_pictures.edit(picture, command, seed=seed, reference=reference)


def main():
    from PIL import Image
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("picture")
    p.add_argument("command")
    p.add_argument("out")
    p.add_argument("--reference", help="a picture to copy a design from")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    ref = Image.open(a.reference).convert("RGB") if a.reference else None
    generate(Image.open(a.picture).convert("RGB"), a.command, ref, a.seed).save(a.out)
    slicer_pictures.stop()  # the GPU is free again
    print("wrote", a.out)


if __name__ == "__main__":
    main()
