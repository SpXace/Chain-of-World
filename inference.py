#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CoW: Chain-of-World for physically consistent video editing."""

import argparse
import gc
import json
import math
import os
from pathlib import Path
import re
import subprocess
import warnings

# Local checkpoints only; do not download models implicitly.
os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "True")
os.environ.setdefault("DIFFSYNTH_ATTENTION_IMPLEMENTATION", "torch")

ROOT = Path(__file__).resolve().parent
FPS = 24
REWRITE_FPS = 4
MAX_PIXELS = 480 * 832
REWRITE_PIXELS = 409920
SECTIONS = (
    "subject_definitions:", "summary:", "retention_analysis:",
    "detailed_description:", "overall_soundscape:", "non_diegetic_music:",
)
# Preserve the instruction format used to train the released reasoner.
PLAN_PROMPT = (
    "First analyse the physics of this edit and write the plan as compact JSON inside <plan></plan> (scene, "
    "subject, physical cause -> effect analysis, timeline, what stays unchanged, pitfalls). Then rewrite the short "
    "video-editing instruction into the detailed MiniMax-H3 prompt for this video, following the plan, with the six "
    "sections subject_definitions, summary, retention_analysis, detailed_description, overall_soundscape and "
    "non_diegetic_music, with timestamped segments that cover the whole clip.\n"
    "Video duration: {dur}\nInstruction: {ins}"
)


def video_info(path):
    data = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,duration,nb_frames,avg_frame_rate:format=duration",
        "-of", "json", str(path),
    ]))
    stream = data["streams"][0]
    from fractions import Fraction
    rate = float(Fraction(stream["avg_frame_rate"]))
    if rate <= 0:
        raise ValueError("Invalid video frame rate.")
    try:
        duration = int(stream["nb_frames"]) / rate
    except (KeyError, ValueError):
        duration = float(stream.get("duration") or data.get("format", {}).get("duration", 0))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid video duration.")
    return int(stream["width"]), int(stream["height"]), duration


def aligned_canvas(width, height, max_pixels=MAX_PIXELS):
    scale = min(1.0, math.sqrt(max_pixels / (width * height)))
    w = max(32, int(width * scale / 32) * 32)
    h = max(32, int(height * scale / 32) * 32)
    if w * h > max_pixels:
        raise ValueError("Video aspect ratio is too extreme for the selected pixel budget.")
    return w, h


def aligned_frames(duration):
    count = (math.floor(duration * FPS + 1e-6) - 5) // 17 * 17 + 5
    if count < 22:
        raise ValueError("Input clip must contain at least 22 frames at 24 fps.")
    return count


def timestamp(seconds):
    ms = round(seconds * 1000)
    minutes, ms = divmod(ms, 60000)
    sec, ms = divmod(ms, 1000)
    return f"{minutes:02d}:{sec:02d}.{ms:03d}"


def valid_prompt(text):
    positions = [text.find(section) for section in SECTIONS]
    return all(p >= 0 for p in positions) and positions == sorted(positions) and bool(
        re.search(r"\d\d:\d\d\.\d\d\d - \d\d:\d\d\.\d\d\d", text)
    )


def rewrite_instruction(path, instruction, reasoner_dir, duration, width, height,
                        device, dtype, seed, explicit_plan=False):
    import numpy as np
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    w, h = aligned_canvas(width, height, REWRITE_PIXELS)
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-t", f"{duration:.3f}", "-i", str(path),
        "-vf", f"fps={REWRITE_FPS},scale={w}:{h}:flags=bicubic",
        "-frames:v", "64", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ])
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    if len(frames) == 0:
        raise ValueError("No frames decoded from input video.")
    if len(frames) == 1:
        frames = np.repeat(frames, 2, axis=0)
    video = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2)
    metadata = {
        "fps": float(REWRITE_FPS), "frames_indices": list(range(len(video))),
        "total_num_frames": len(video), "duration": len(video) / REWRITE_FPS,
    }

    torch.manual_seed(seed)
    processor = AutoProcessor.from_pretrained(str(reasoner_dir), local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(reasoner_dir), dtype=dtype, attn_implementation="sdpa",
        device_map={"": device}, local_files_only=True,
    ).eval()
    message = [{"role": "user", "content": [
        {"type": "video"},
        {"type": "text", "text": PLAN_PROMPT.format(dur=timestamp(duration), ins=instruction)},
    ]}]
    text = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
    if not explicit_plan:
        text += "<plan>{}</plan>\n"
    inputs = processor(
        text=[text], videos=[video], video_metadata=[metadata],
        do_sample_frames=False, do_resize=False, return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        for attempt in range(3):
            sampling = {"do_sample": False} if attempt == 0 else {
                "do_sample": True, "temperature": 0.7, "top_p": 0.9,
            }
            output = model.generate(
                **inputs, max_new_tokens=6000 if explicit_plan else 3000, **sampling,
            )
            prompt = processor.batch_decode(
                output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
            )[0].strip()
            if "</plan>" in prompt:
                prompt = prompt.split("</plan>", 1)[1].strip()
            if valid_prompt(prompt):
                break
        else:
            warnings.warn("Reasoner output did not match the expected six-section format.")
    del model, inputs, output, processor
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    return prompt


def model_components(base):
    def shards(folder):
        files = sorted((base / folder).glob("model-*-of-*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No model shards in {base / folder}")
        if any(file.stat().st_size == 0 for file in files):
            raise ValueError(f"Empty model shard in {base / folder}")
        match = re.fullmatch(r"model-(\d+)-of-(\d+)\.safetensors", files[0].name)
        if not match:
            raise ValueError(f"Unexpected model shard name: {files[0].name}")
        total = int(match[2])
        expected = {f"model-{i:05d}-of-{total:05d}.safetensors" for i in range(1, total + 1)}
        if {file.name for file in files} != expected:
            raise ValueError(f"Incomplete shard set in {base / folder}")
        return [str(file) for file in files]

    vaes = [base / "video_vae/source/model.safetensors", base / "audio_vae/model.safetensors"]
    for path in vaes:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty weight file: {path}")
    if not (base / "processor").is_dir():
        raise FileNotFoundError(base / "processor")
    return [shards("text_encoder"), *(str(p) for p in vaes), shards("transformer")]


def reference_frames(path, width, height, count, resize_mode):
    import imageio.v2 as imageio
    from PIL import Image, ImageOps

    frames = []
    with imageio.get_reader(str(path)) as reader:
        metadata = reader.get_meta_data()
        rate = metadata["fps"]
        total = reader.count_frames()
        if not total or rate <= 0:
            raise ValueError("Invalid source video.")
        available = math.floor(metadata.get("duration", total / rate) * FPS)
        keep = min(count, (available - 5) // 17 * 17 + 5)
        if keep < 22:
            raise ValueError("Source video is too short after frame alignment.")
        for index in range(keep):
            source_index = min(round(index * rate / FPS), total - 1)
            image = Image.fromarray(reader.get_data(source_index)).convert("RGB")
            if resize_mode == "crop":
                image = ImageOps.fit(image, (width, height), method=Image.Resampling.BILINEAR)
            else:
                image = image.resize((width, height), Image.Resampling.BILINEAR)
            frames.append(image)
    return frames + [frames[-1]] * (count - len(frames))


def edit_video(args, prompt, width, height, frames, device, dtype):
    import torch
    from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline, ModelConfig
    from diffsynth.utils.data.audio_video import write_video_audio

    vram = {
        "offload_dtype": dtype, "offload_device": "cpu",
        "onload_dtype": dtype, "onload_device": "cpu",
        "preparing_dtype": dtype, "preparing_device": device,
        "computation_dtype": dtype, "computation_device": device,
    }
    limit = args.memory_limit
    if limit is None and torch.device(device).type == "cuda":
        limit = max(1.0, torch.cuda.mem_get_info(device)[1] / 1024**3 - 8)
    pipe = MiniMaxH3Pipeline.from_pretrained(
        torch_dtype=dtype, device=device,
        model_configs=[ModelConfig(path=group, **vram) for group in model_components(args.base_model)],
        processor_config=ModelConfig(path=str(args.base_model / "processor")),
        vram_limit=limit,
    )
    pipe.load_lora(pipe.dit, str(args.editor_weights))
    source = reference_frames(args.video, width, height, frames, args.resize_mode)
    references = [{"type": "video", "video": source}]
    with torch.inference_mode():
        video, audio = pipe(
            prompt=prompt, height=height, width=width, num_frames=frames,
            num_inference_steps=args.steps, cfg_scale=args.cfg, seed=args.seed,
            references=references, ref_image_short_edge=2048, ref_video_short_edge=480,
            ref_video_max_pixels=MAX_PIXELS, tiled=True,
        )
    if len(video) != frames or any(frame.size != (width, height) for frame in video):
        raise RuntimeError("Unexpected output frame count or canvas size.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_video_audio(video=video, audio=audio, output_path=str(args.output),
                      fps=FPS, audio_sample_rate=pipe.audio_vae.sample_rate)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    instruction = parser.add_mutually_exclusive_group(required=True)
    instruction.add_argument("--instruction", help="Short natural-language editing instruction.")
    instruction.add_argument("--prompt-file", type=Path, help="Detailed instruction; bypass the reasoner.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reasoner", type=Path, default=ROOT / "weights/reasoner")
    parser.add_argument("--editor-weights", type=Path, default=ROOT / "weights/editor.safetensors")
    parser.add_argument("--base-model", type=Path, required=True, help="Local Ref2VA base model directory.")
    parser.add_argument("--explicit-plan", action="store_true", help="Generate an explicit plan before rewriting.")
    parser.add_argument("--save-prompt", type=Path, help="Optionally save the rewritten text.")
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--cfg", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda", help="PyTorch compute device.")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--memory-limit", type=float, help="Optional model loading memory budget (GiB).")
    parser.add_argument("--max-pixels", type=int, default=MAX_PIXELS)
    parser.add_argument("--max-duration", type=float, default=8.0)
    parser.add_argument("--resize-mode", choices=["stretch", "crop"], default="stretch")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.video.is_file():
        raise FileNotFoundError(args.video)
    if not args.editor_weights.is_file() or args.editor_weights.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty editor weights: {args.editor_weights}")
    if args.instruction is not None and not args.reasoner.is_dir():
        raise FileNotFoundError(args.reasoner)
    if args.steps < 1 or args.max_pixels < 1024 or args.max_duration <= 0:
        raise ValueError("Invalid step count, pixel budget or clip duration.")
    if args.memory_limit is not None and args.memory_limit <= 0:
        raise ValueError("Memory limit must be positive.")
    if args.output.resolve() == args.video.resolve():
        raise ValueError("Input and output must be distinct files.")
    model_components(args.base_model)
    import torch
    device = str(torch.device(args.device))
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested compute device is unavailable.")
    dtype = getattr(torch, args.dtype)
    src_w, src_h, source_duration = video_info(args.video)
    duration = min(source_duration, args.max_duration)
    width, height = aligned_canvas(src_w, src_h, args.max_pixels)
    frames = aligned_frames(duration)
    if args.prompt_file:
        prompt = args.prompt_file.read_text(encoding="utf-8").strip()
    else:
        prompt = rewrite_instruction(
            args.video, args.instruction, args.reasoner, duration, src_w, src_h,
            device, dtype, args.seed, args.explicit_plan,
        )
    if not prompt:
        raise ValueError("Empty editing prompt.")
    if args.save_prompt:
        args.save_prompt.parent.mkdir(parents=True, exist_ok=True)
        args.save_prompt.write_text(prompt + "\n", encoding="utf-8")
    edit_video(args, prompt, width, height, frames, device, dtype)


if __name__ == "__main__":
    main()
