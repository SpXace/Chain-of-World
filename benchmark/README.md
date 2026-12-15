# CoW-Bench

CoW-Bench evaluates whether video edits produce physically consistent scene changes. This repository provides instructions, task and physics labels, and evaluation checklists for 140 cases.

## Prepare the videos

The 140 source videos will be released separately on [Hugging Face](https://huggingface.co/datasets?search=Chain-of-World) (release pending). Once available, copy the dataset’s `videos/` directory to `benchmark/videos/` and verify the files from the repository root.

```bash
(cd benchmark && sha256sum -c SHA256SUMS)
```

## Contents after setup

```text
benchmark/
├── SHA256SUMS
├── cases.json
├── checklists.json
├── videos/
│   ├── CoW-0001.mp4
│   └── ... (140 source videos total)
└── README.md
```

There are 93 addition cases and 47 removal cases, with 20 cases in each of the seven physical-consequence categories:

- Fluids
- Deformation and cutting
- Shadow and lighting
- Collision and chain reaction
- Support, load, and traction
- Smoke, fire, and heat
- Reflection and transmission

## Case metadata

Each entry in `cases.json` contains a public case ID, the relative source-video path, original editing instruction, task direction, physics category, and video dimensions, duration and frame count.

- `instruction` is the original benchmark user query, used for evaluation and baseline comparisons.
- `reasoner_instruction` is the exact input to the CoW reasoner in the main experiments, with the standard scene-preservation clause appended.
- `inference_num_frames` is the aligned frame count used for the video editor.

Use `reasoner_instruction` as the `--instruction` input for reproducing CoW's two-stage inference. Use the original source videos without transcoding.

## Evaluation checklists

Each entry of `checklists.json` joins with `cases.json` using its `id` field. Its `items` list contains one edit check and one or more physics checks, with question (`q`), pass/fail criteria, and a physical-law label where applicable. Across the 140 cases there are 140 edit checks and 390 physics checks.

The evaluation compares the source video with the edited output and assesses each checklist item. A major shot recomposition is treated as an edit failure. The paper describes the per-item verdicts, additional-violation penalties, three-run aggregation and score definitions. See the paper for the complete evaluation protocol.
