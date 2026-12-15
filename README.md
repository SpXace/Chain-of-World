<div align="center">

<h1>Chain-of-World</h1>
<h3>Video Editing Where the World Follows the Laws of Physics</h3>

Zikang&nbsp;Wang<sup>1,2,&ast;</sup> · Zhao&nbsp;Wang<sup>2,&ast;</sup> · Zhengtao&nbsp;Wu<sup>2</sup> · Zihao&nbsp;Pan<sup>3</sup> · Zhengrong&nbsp;Yue<sup>1</sup><br>
Xiangyu&nbsp;Zeng<sup>4</sup> · Wei&nbsp;Li<sup>2</sup> · Bo&nbsp;Zheng<sup>2</sup> · Yali&nbsp;Wang<sup>5,†</sup> · Mengting&nbsp;Chen<sup>2,‡</sup>

<p align="center">
  <img src="assets/logos/sjtu.png" width="165" align="middle" alt="Shanghai Jiao Tong University">&nbsp;&nbsp;&nbsp;
  <img src="assets/logos/alibaba.png" width="123" align="middle" alt="Alibaba">&nbsp;&nbsp;&nbsp;
  <img src="assets/logos/sysu.png" width="149" align="middle" alt="Sun Yat-sen University">&nbsp;&nbsp;&nbsp;
  <img src="assets/logos/nju.png" width="138" align="middle" alt="Nanjing University">&nbsp;&nbsp;&nbsp;
  <img src="assets/logos/mmlab.png" width="92" align="middle" alt="MMLab at SIAT">
</p>

¹ SJTU · ² Alibaba · ³ SYSU · ⁴ NJU · ⁵ MMLab&nbsp;@&nbsp;SIAT<br>
<sub>* Equal contribution · † Corresponding author · ‡ Project leader</sub>

[Examples](#examples) · [Method](#method) · [Results](#results) · [Quick start](#quick-start) · [CoW-Bench](./benchmark/README.md) · [License](#license)

</div>

Remove a bird from a pond and its wake should disappear too. **Chain-of-World (CoW)** predicts how an edit affects the surrounding scene, then renders those changes over time. On CoW-Bench, CoW achieves **77.1% edit success** and a **0.810 physics score** across 140 cases.

## Examples

**Left: Original video** &nbsp; · &nbsp; **Right: AI-generated edit by Chain-of-World using MiniMax H3**

Select either preview to open the full comparison video.

### Addition · Pinecone

*Drop a pinecone and let it slide off the leaf.*

[![A pinecone strikes a snow-covered leaf and slips off](assets/demos/pinecone.gif)](assets/demos/pinecone.mp4)

[▶ Watch the full comparison (MP4, 8 s)](assets/demos/pinecone.mp4) &nbsp; · &nbsp; Watch the snow scatter on impact.

### Removal · Heron

*Remove the heron and its reflection.*

[![Heron removal with a comparison of the water surface](assets/demos/heron.gif)](assets/demos/heron.mp4)

[▶ Watch the full comparison (MP4, 8 s)](assets/demos/heron.mp4) &nbsp; · &nbsp; The wake fades while the reflections of the reeds remain.

## Method

![Figure 2. CoW generation, verification and training](assets/figure2.png)

1. **Reason about physical consequences.** A fine-tuned Qwen3-VL reasoner expands a short instruction into a description of contact, motion, secondary effects and details to preserve.
2. **Render the edit.** A MiniMax H3 editor with a learned LoRA uses this description and the original clip to render the scene.
3. **Distill the reasoning.** CoW-Data contains 6.2K training examples. The paper also studies a standalone editor that learns from detailed descriptions and accepts short instructions directly. The inference script here runs the two-stage system.

## Results

### End-to-end editing on CoW-Bench

Selected results from Table 2 of the paper. Models receive the original short requests. Add and Remove report edit success across 93 addition and 47 removal cases. Physics is the mean physics score on a 0–1 scale.

| Method | Edit success | Physics | Add | Remove |
|:--|--:|--:|--:|--:|
| **Chain-of-World** | **77.1%** | **0.810** | **69.9%** | **91.5%** |
| HappyHorse 1.0 | 57.1% | 0.702 | 45.2% | 80.9% |
| Kling V3 Omni | 54.3% | 0.644 | 35.5% | **91.5%** |
| Bernini | 47.9% | 0.639 | 33.3% | 76.6% |
| MiniMax H3 | 41.4% | 0.435 | 40.9% | 42.6% |

### What does physical reasoning add?

**Table 7 · Prompt controls on CoW-Bench.** We keep the trained Editor fixed and vary its input. *Query* uses a minimal instruction. *Description* adds scene and edit details but omits physical consequences. In *Full CoW*, the trained Reasoner writes an instruction from the video and the original request. This last row is the full system from Table 2.

| Editor input | Add success | Add physics | Remove success | Remove physics | Overall success | Overall physics |
|:--|--:|--:|--:|--:|--:|--:|
| Query | 48.4% | 0.546 | 57.4% | 0.603 | 51.4% | 0.565 |
| Description | 54.8% | 0.597 | 87.2% | 0.842 | 65.7% | 0.679 |
| **Full CoW** | **69.9%** | **0.765** | **91.5%** | **0.897** | **77.1%** | **0.810** |

Compared with Description, Full CoW improves overall edit success by **11.4 percentage points** and the mean physics score by **0.131**. The success gain is larger for addition (+15.1 points) than for removal (+4.3 points).

<p align="center">
  <img src="assets/prompt-controls.png" alt="Prompt comparison. Removing the helicopter clears the rotor spray, and adding a skillet produces a plume where the powder hits it." width="650">
</p>

**Figure 5 · Same editor, different physical details.** The middle and right columns show AI-generated edits using MiniMax H3. Both prompts produce the requested object edits. Look at the water below the helicopter and the point where the powder hits the skillet.

## Quick start

The [inference script](inference.py), [case metadata](benchmark/cases.json) and [evaluation checklists](benchmark/checklists.json) are included here. Model checkpoints and source videos are distributed separately. The CoW-Bench video release on Hugging Face is pending.

### 1. Models and weights

| Component | Base model | CoW weights | Loading method |
| --- | --- | --- | --- |
| Physical reasoner | [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | `weights/reasoner/` | Full fine-tuned Transformers checkpoint |
| Video editor | [MiniMax-H3 Ref2VA](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/main/Ref2VA) | `weights/editor.safetensors` | Rank-32 LoRA on the video diffusion transformer (DiT) |

The reasoner checkpoint contains the full fine-tuned model, tokenizer and processor. It does not require a separate download of Qwen3-VL-8B-Instruct.

The editor checkpoint contains **only the CoW LoRA weights**. Download the original, non-Turbo MiniMax-H3 **Ref2VA** base model separately. The other components (text encoder, video VAE, audio VAE and processor) are loaded from this base model, without modification.

The inference script loads the base pipeline using DiffSynth-Studio's `MiniMaxH3Pipeline.from_pretrained()` and applies the CoW adapter directly to its DiT:

```python
pipe = MiniMaxH3Pipeline.from_pretrained(...)
pipe.load_lora(pipe.dit, str(editor_weights))
```

No additional training adapter is required. The LoRA is not applied to the reasoner, text encoder or VAEs.

### 2. Install dependencies

Use a fresh Python environment (Python 3.11 is recommended) and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Install FFmpeg and FFprobe with your operating system's package manager, and ensure both commands are available on your PATH.

### 3. Prepare the models and videos

Place the CoW checkpoints under `weights/` as shown below. To run the benchmark after the video release, copy the dataset’s `videos/` directory to `benchmark/videos/`.

Download the Ref2VA component of the official model repository:

```bash
hf download MiniMaxAI/MiniMax-H3 \
  --include "Ref2VA/*" \
  --local-dir ./base_models/MiniMax-H3
```

If access requires authentication, use `hf auth login` locally. See the [original model repository](https://huggingface.co/MiniMaxAI/MiniMax-H3) for its terms of use.

Organize the files as follows:

```text
Chain-of-World/
├── inference.py
├── README.md
├── weights/
│   ├── editor.safetensors
│   └── reasoner/
│       ├── model.safetensors
│       ├── config.json
│       ├── generation_config.json
│       ├── processor_config.json
│       ├── tokenizer.json
│       ├── tokenizer_config.json
│       └── chat_template.jinja
├── benchmark/
│   ├── README.md
│   ├── cases.json
│   ├── checklists.json
│   └── videos/
└── base_models/
    └── MiniMax-H3/
        └── Ref2VA/
            ├── processor/
            ├── text_encoder/
            │   └── model-*-of-*.safetensors
            ├── transformer/
            │   └── model-*-of-*.safetensors
            ├── video_vae/
            │   └── source/model.safetensors
            └── audio_vae/
                └── model.safetensors
```

The CoW checkpoint files are included in the release package; the external base model is not included.

### 4. Run inference

Run the following example from the repository root with your own input video:

```bash
python inference.py \
  --video input.mp4 \
  --instruction "Add a clear glass marble rolling across the table." \
  --base-model ./base_models/MiniMax-H3/Ref2VA \
  --output edited.mp4
```

The script loads the reasoner from `weights/reasoner/` and the editor LoRA from `weights/editor.safetensors` by default. To override these locations, use `--reasoner` and `--editor-weights`.

The output is an MP4 video. The script uses local model files only and does not call a remote inference service.

#### Save or reuse a detailed instruction

Use `--save-prompt prompt.txt` to save the generated physical instruction. To bypass the reasoner and edit a video using an existing detailed instruction:

```bash
python inference.py \
  --video input.mp4 \
  --prompt-file prompt.txt \
  --base-model ./base_models/MiniMax-H3/Ref2VA \
  --output edited.mp4
```

Use `--explicit-plan` to enable explicit physical planning before rewriting. By default, the fine-tuned reasoner directly produces the detailed instruction using the empty-plan prefix.

### 5. Default inference parameters

| Parameter | Default |
| --- | --- |
| Reasoner sampling rate | 4 fps |
| Maximum reasoner frames | 64 |
| Output frame rate | 24 fps |
| Output pixel budget | 399,360 pixels (480p equivalent) |
| Maximum clip duration | 8 seconds |
| Denoising steps | 28 |
| Classifier-free guidance | 1.0 |
| Random seed | 42 |
| Model precision | bfloat16 |

The output canvas is aligned to multiples of 32. The frame count is aligned to the video model's temporal grid of `17n + 5` frames.

The `--device`, `--dtype`, and `--memory-limit` options configure execution for your local environment. Run `python inference.py --help` for all options.

### 6. CoW-Bench

The complete [CoW-Bench](./benchmark/README.md) evaluation set contains 140 source videos, original editing instructions, task and physical-consequence labels, and per-case evaluation checklists. For the two-stage CoW protocol, use the `reasoner_instruction` field in `benchmark/cases.json`. See the benchmark README for details.

## License

The original Chain-of-World source code in this repository is licensed under the [Apache License 2.0](./LICENSE).

This license covers code only. It excludes model weights, datasets (including CoW-Bench annotations and checklists), videos, images, figures, logos, and other non-code materials. Third-party code and dependencies retain their respective licenses.

### MiniMax H3

Chain-of-World uses MiniMax H3 Ref2VA as its video editor base model. The [MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) governs MiniMax H3 and its model derivatives, including the CoW editor LoRA. The Apache License 2.0 above does not cover these weights.

This repository does not distribute the base model or the adapter weights. Download the base model separately from [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/main/Ref2VA) and review the agreement and its Acceptable Use Policy before use.
