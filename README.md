# Clinical notes from dialogue

This project turns a doctor–patient transcript into a JSON note with five fields — `chief_complaint`, `history`, `medications`, `assessment` and `plan`. It uses simulated [ACI-Bench](https://github.com/wyim/aci-bench) visits. Use fictional examples only. The model can invent medication doses.

![Training, evaluation and serving pipeline](architecture.svg)

The notebook fine-tunes Qwen2.5-1.5B-Instruct with Unsloth QLoRA. It trains a small adapter while keeping the 4-bit base weights frozen. It compares both models on the same 50 held-out visits, merges the adapter, then runs a sample request through llama.cpp using a Q4_K_M GGUF file.

**[Download the trained LoRA adapter](https://huggingface.co/ShekharNayak/clinical-notes-qlora/tree/main)** · Requires [Qwen2.5-1.5B-Instruct (4-bit)](https://huggingface.co/unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit). To get the weights, config and tokenizer together, run `hf download ShekharNayak/clinical-notes-qlora --local-dir adapter`.

## Reproduce training on Google Colab

1. [Open the notebook](https://colab.research.google.com/github/ShadowOO7/clinical-notes-qlora/blob/main/colab.ipynb) and sign in. Use a fresh hosted session. No local setup or Drive mount is needed.
2. Choose **Runtime → Change runtime type → T4 GPU → Save**. Select **Runtime → Run all**. The first cell should show **Tesla T4**.
3. The notebook installs dependencies and runs [run.sh](run.sh). Wait for the sample response and `Schema valid: True`. The reported 132 seconds covers training only. Evaluation and compiling llama.cpp take longer.
4. Save `results.zip` before disconnecting. If the download doesn’t start, open **Files** in Colab, right-click `results.zip` and choose **Download**.

The ZIP contains the adapter in `run/adapter/`, predictions in `base.jsonl` and `tuned.jsonl`, scores in `results.txt`, training stats in `training.json` and the example exchange in `demo.txt`. The standalone model stays in Colab. Download `/content/clinical-notes-qlora/run/notes.gguf` separately if you need it.

## Results

Scores are measured before GGUF conversion. Valid JSON requires exactly five string fields.

| 50 shortest test visits | Valid JSON | ROUGE-L | ROUGE-L ignoring code fences |
|---|---:|---:|---:|
| Base | 0/50 | 0.000 | 0.099 |
| Fine-tuned | 50/50 | 0.293 | 0.293 |

**All 50 tuned histories were empty.** The model learned the format but missed clinical detail. Invalid outputs scored zero. Markdown fences appeared in 38 base responses. References are short [extracts from note sections](prepare.py).

Unsloth QLoRA · 67 visits · rank 16 · LR 2e-4 · 2 epochs · 132 s · 7.67 GiB peak allocated on a Tesla T4.

<details>
<summary>Five unsupported claims in tuned notes</summary>

| Visit | Output | Dialogue |
|---|---|---|
| D2N091 | Fosamax daily | One tablet per week |
| D2N096 | Tylenol for 3–4 days before symptoms | Two or three days for pain |
| D2N104 | Methotrexate 7.5 mg weekly | No dose stated |
| D2N172 | Clinician reviewed current labs | No such review documented |
| D2N186 | Meloxicam 75 mg daily | No dose stated |

</details>

<details>
<summary>Example request and response · llama.cpp</summary>

[Request](demo.py) — “What brings you in?” “A dry cough for two days.” “Please return on Friday.”

```json
{"chief_complaint":"Dry cough for 2 days.","history":"Mr.","medications":"","assessment":"Dry cough.","plan":"Please return on Friday."}
```

The response kept the follow-up but invented the title “Mr.” The demo server stops after this request. To try another fictional visit, edit the dialogue in `demo.py` using Colab’s Files panel. Run this in a new cell in the same session to reuse the GGUF without retraining.

```bash
%%bash
cd /content/clinical-notes-qlora
run/llama.cpp/build/bin/llama-server -m run/notes.gguf --host 127.0.0.1 --port 18081 -c 4096 >run/server.log 2>&1 &
pid=$!
trap 'kill "$pid"' EXIT
curl -fsS --retry 30 --retry-connrefused --retry-delay 1 http://127.0.0.1:18081/health && python demo.py
```

</details>

<details>
<summary>With another week and a larger GPU</summary>

I’d check the training labels against each dialogue and fix missing histories. I’d train on full visits and select checkpoints using the validation split. I’d compare medication errors and omissions before and after quantization.

</details>

About 0.8 hours of active work with OpenAI Codex, including an [earlier M2 pilot](https://github.com/ShadowOO7/clinical-notes-qlora/tree/f8919ed). Tools and references include [Unsloth](https://unsloth.ai/docs), [MLX-LM](https://github.com/ml-explore/mlx-lm) and [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/b6500).
