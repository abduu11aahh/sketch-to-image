"""Generate reproducible sketch-conditioned images and comparison sheets."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CONTROL = "lllyasviel/sd-controlnet-scribble"


def run(plan, output, device_name):
    import torch
    from PIL import Image, ImageDraw, ImageOps
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler

    device = device_name
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    control = ControlNetModel.from_pretrained(CONTROL, torch_dtype=dtype, use_safetensors=True)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        BASE, controlnet=control, torch_dtype=dtype, use_safetensors=True
    ).to(device)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    output.mkdir(parents=True, exist_ok=True)
    for case in plan["cases"]:
        with Image.open(ROOT / case["sketch"]) as source:
            gray = ImageOps.exif_transpose(source).convert("L")
            gray = ImageOps.pad(gray, (512, 512), color=255)
        guide = ImageOps.invert(gray).point(lambda v: 255 if v >= 100 else 0).convert("RGB")
        prefix = output / Path(case["sketch"]).stem
        guide.save(prefix.with_name(prefix.name + "-guide.png"))
        scales = plan["scales"]
        sheet = Image.new("RGB", (256 * (len(scales) + 1), 288), "white")
        labels = ImageDraw.Draw(sheet)
        sheet.paste(gray.resize((256, 256)).convert("RGB"), (0, 0))
        labels.text((10, 264), "Input sketch", fill="black")
        for index, scale in enumerate(scales, 1):
            generator = torch.Generator(device="cpu").manual_seed(plan["seed"])
            result = pipe(
                prompt=case["prompt"], image=guide, generator=generator,
                width=512, height=512, num_inference_steps=plan["steps"],
                guidance_scale=plan["guidance"], controlnet_conditioning_scale=scale,
            ).images[0]
            result.save(prefix.with_name(f"{prefix.name}-scale-{scale}.png"))
            sheet.paste(result.resize((256, 256)), (256 * index, 0))
            labels.text((256 * index + 10, 264), f"ControlNet scale {scale}", fill="black")
        sheet.save(prefix.with_name(prefix.name + "-comparison.png"))
    metadata = dict(plan, models=[BASE, CONTROL], device=device, torch_version=str(torch.__version__))
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "experiments.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Validate the plan and list planned runs")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    for case in plan["cases"]:
        if not (ROOT / case["sketch"]).is_file():
            parser.error(f"Missing sketch {case['sketch']}")
    if any(scale < 0 for scale in plan["scales"]):
        parser.error("ControlNet scales must be non-negative")
    if args.dry_run:
        for case in plan["cases"]:
            print(case["sketch"], "| scales:", plan["scales"], "|", case["prompt"])
        return
    run(plan, args.output, args.device)


if __name__ == "__main__":
    main()
