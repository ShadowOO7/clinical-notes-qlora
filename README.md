# Clinical notes from dialogue

Fine-tune Qwen2.5-1.5B-Instruct on simulated [ACI-Bench](https://github.com/wyim/aci-bench) visits. Each note has five JSON fields — chief complaint, history, medications, assessment and plan.

![Training, evaluation and serving pipeline](architecture.svg)

**[Open in Colab](https://colab.research.google.com/github/ShadowOO7/clinical-notes-qlora/blob/main/colab.ipynb)** · Select a free T4 and **Run all**. The notebook downloads `results.zip` with the adapter, predictions and metrics.

## Results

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
<summary>llama.cpp smoke test · merged Q4_K_M</summary>

[Request](demo.py) — “What brings you in?” “A dry cough for two days.” “Please return on Friday.”

```json
{"chief_complaint":"Dry cough for 2 days.","history":"Mr.","medications":"","assessment":"Dry cough.","plan":"Please return on Friday."}
```

The response kept the follow-up but invented the title “Mr.”

</details>

<details>
<summary>With another week and a larger GPU</summary>

I’d check the training labels against each dialogue and fix missing histories. I’d train on full visits and select checkpoints using the validation split. I’d compare medication errors and omissions before and after quantization.

</details>

About 0.8 hours of active work with OpenAI Codex, including an [earlier M2 pilot](https://github.com/ShadowOO7/clinical-notes-qlora/tree/f8919ed). Tools and references include [Unsloth](https://unsloth.ai/docs), [MLX-LM](https://github.com/ml-explore/mlx-lm) and [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/b6500).
