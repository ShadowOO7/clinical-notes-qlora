# Five-field visit notes

[Open the Unsloth workflow in Colab](https://colab.research.google.com/github/ShadowOO7/clinical-notes-qlora/blob/main/colab.ipynb) · Select a free T4 before Run all.

Research exercise on simulated English visits. Do not use for clinical decisions. The measured run used MLX-LM on an Apple M2 with 8 GB unified memory. Colab required sign-in. The CUDA Unsloth recipe is included but untested.

## Data and scope

[Yim et al., ACI-Bench](https://github.com/wyim/aci-bench/tree/b909b2bb9cf1d19de08df15cddde7bd0179665e4) provides simulated conversations with narrative notes. From 120 official test visits I selected the 50 shortest by dialogue character count, breaking ties by encounter ID. This favors short visits. No exact normalized dialogue or ID overlaps the 67 training visits. Validation was unused.

The source has no gold five-field JSON. prepare.py maps headings to strings and takes leading sentences up to 25 words per field, cutting a long first sentence if necessary. In combined assessment and plan sections, short problem headings become assessments and treatment or other non-reasoning bullets become plans. This can miss prose plans or lose qualifiers. Empty strings mean no extracted section. Nonempty test counts in schema order were 47, 46, 12, 48 and 48. Medication facts embedded in history can therefore be penalized. The prompt asks to omit names, but reference prose may retain simulated names. Keep local logs private. The server binds to loopback and no transcript is needed for adapter distribution.

## Reproduce on Apple Silicon

Use Python 3.11, Git, CMake and Xcode command line tools. Run from the project root in a fresh environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install mlx-lm==0.32.2
mkdir -p run
git clone https://github.com/wyim/aci-bench run/aci
git -C run/aci checkout b909b2bb9cf1d19de08df15cddde7bd0179665e4
python prepare.py run/aci
hf download mlx-community/Qwen2.5-1.5B-Instruct-4bit --revision 8b403126fc14f14cfc99bb4cfa72ecbc129ea677 --local-dir run/base_model
bash mac.sh run/base_model
mlx_lm.fuse --model run/base_model --adapter-path run/mac_adapter --save-path run/merged --dequantize
pip install torch
bash export.sh
```

Qwen2.5-1.5B-Instruct, 4-bit groups of 64, last four blocks, 1.319M trainable parameters, rank 8, scale 20, dropout 0, Adam at 0.0002, seed 0, batch 1, 16 steps (one epoch on the shortest 16 training visits), prompt masked, checkpointing on. Longest training example 1,337 tokens under a 3,072 limit. Training CLI wall time including startup was 67.643 seconds. Peak allocation was not printed by this CLI. The M2 has shared memory, no separate VRAM. Merging dequantizes the MLX checkpoint before a second quantization, which may compound error.

## Unsloth alternative on a fresh T4 runtime

Clone the repo, enter it, run `pip install unsloth` then `bash run.sh`. Use a separate checkout to avoid mixing results. Requires Python, CUDA PyTorch, CMake, Git and a C++ compiler. The script records the package environment. This planned run uses all 67 training visits, NF4 base, rank 16, alpha 32, two epochs, batch 1 with four accumulation steps, 8-bit AdamW, LR 0.0002 and seed 42. It measures synchronized training seconds and peak CUDA allocated and reserved memory in run/training.json. Long prompts keep the first and last 1,792 tokens, potentially omitting evidence. Generation allows 512 tokens. The PEFT adapter goes in run/adapter. No CUDA numbers are claimed.

## Evaluation

Same system message, full dialogue and greedy decoding with 256 new tokens for both MLX runs. No grammar constraints. Strict validity requires a bare JSON object with exactly five string fields. ROUGE-L F1 uses lowercase alphanumeric tokens across the five values in fixed order, averaged across all visits with invalid outputs scored zero. The last column permits stripping an outer Markdown fence before scoring. Neither metric verifies factual support. Predictions are evaluated before GGUF conversion.

| MLX run | Strict JSON | Strict ROUGE-L | Fence-tolerant ROUGE-L |
|---|---:|---:|---:|
| Base | 0/50 (0%) | 0.0000 | 0.1698 |
| Adapter | 35/50 (70%) | 0.2382 | 0.2382 |

All base outputs used Markdown fences. The adapter reused the identical generic diagnosis and treatment discussion in 17 of 50 visits. D2N188 degenerates into repeated “lateral” tokens. D2N107 changes back pain into foot pain. The format gain does not establish better clinical reliability. A separate isolated repeat measured 2.369 GiB peak MLX allocation in 52.6 seconds. This excludes other processes and is not CUDA VRAM. An earlier concurrent profiling attempt was killed. The base run was restarted and the tuned run resumed at case 49. All 50 IDs match. To rescore without inference, prepare the data, copy evidence/*.jsonl into run/ and run `python score.py`.

[Download MLX adapter](mlx-adapter.zip) and unpack to run/mac_adapter for use with the pinned MLX checkpoint. Pass the checkpoint path explicitly. The adapter is incompatible with PEFT. Approximate active time was 0.3 hours of AI-assisted work, excluding a long interruption and unattended processing.
## Five manually reviewed base-model errors

These are selected failures, not a prevalence estimate. Compare the raw outputs in evidence with the matching dialogue IDs from prepare.py. The conversation is the source of truth.

| Encounter | Generated claim | What the conversation supports |
|---|---|---|
| D2N184 | “normal gait” | The exam describes an antalgic gait, slight limp and decreased speed. The output also mentions the limp, contradicting itself. |
| D2N188 | “injured for three years” | Three years answers how long the patient has been mountain biking. The clinician calls the sprain acute. |
| D2N186 | “Back surgery in November 2022” | The patient says November two thousand twenty. The model shifted the year by two. |
| D2N107 | “no improvement with rest and physical therapy” | Physical therapy is being prescribed. Lack of improvement is a future condition for considering MRI. |
| D2N179 | “prediabetes medication” | The patient credits dietary change. Coreg and Lexapro are discussed for other conditions. |

## With a week and a larger GPU

I would train on longer visits and compare multiple seeds and ranks using only validation data for selection. I would ask a clinician to check projected labels against the dialogue, especially medication status, negations and temporal qualifiers. I would evaluate constrained decoding separately and compare the merged model against Q4_K_M for unsupported claims, memory and latency on target hardware. I would keep drafts local and require clinician review before saving.

## Tools and sources

OpenAI Codex assisted with implementation, execution, review and documentation. Resources included the linked ACI-Bench repository, [Unsloth hardware requirements](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements), [MLX-LM](https://github.com/ml-explore/mlx-lm), [model checkpoint](https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit) and [llama.cpp b6500](https://github.com/ggml-org/llama.cpp/tree/b6500). Only public simulated encounters were used.

## Local serving check

The merged, requantized model ran with llama.cpp b6500 on the M2. The server returned HTTP 200. See [the full request and response](evidence/demo.txt) for the system prompt and parameters. The Q4_K_M file is approximately 940 MiB. Start it manually with `run/llama.cpp/build/bin/llama-server -m run/notes.gguf --host 127.0.0.1 --port 18081 -c 4096` and run `python demo.py` in a second terminal.

The user message was “What brings you in?” / “A dry cough for two days.” / “Please return on Friday.”

```json
{
  "chief_complaint": "Dry cough.",
  "history": "",
  "medications": "",
  "assessment": "Dry cough.",
  "plan": "At this point, I discussed the diagnosis and treatment options with the patient."
}
```

The response omits duration and the actual follow-up instruction. It invents a discussion of diagnosis and treatment. This is a failed content check even though the schema passed. A single served output cannot isolate quantization effects.
