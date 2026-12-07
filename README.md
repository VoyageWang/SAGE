# SAGE

**Skill-routed Agentic Delegation for Tool-integrated Visual Reasoning**<br>
[Yuji Wang](https://voyagewang.github.io/), [Jilin Yu](https://github.com/576469377), Xiaoyu Wang, Tianrui Zhu, Jiajun Dong, Teng Hu, Yi Liu, Dianhai Yu and Yansong Tang<br>
AAAI-27 Main Technical Track · [Paper on OpenReview](https://openreview.net/forum?id=ImpNFzIFC1) · [Models and data](#models-and-training-data) · [Quick start](#quick-start)

SAGE lets a vision-language model delegate the parts of a question that require closer inspection. For each subtask, an orchestrator selects the instruction, visual context, tool and skill. A subagent executes the tool in its own context and returns compact evidence. The orchestrator can then answer the question or delegate another subtask.

[![SAGE builds visual skills from agent trajectories, routes subtasks to a tool-using subagent and collects demonstrations to train the orchestrator.](assets/sage-pipeline.png)](assets/sage-pipeline.png)

*Figure 3 from the paper. The left panel shows how SAGE builds its skill library. The upper right follows a delegation at inference time. The lower right shows how filtered trajectories become training data for the orchestrator.*

## Models and training data

| Resource | Contents | Use |
| --- | --- | --- |
| [SAGE-4B-LoRA](https://huggingface.co/yujl24/SAGE-4B-LoRA) | Orchestrator LoRA for `Qwen/Qwen3.5-4B` | Research use |
| [SAGE-9B-LoRA](https://huggingface.co/yujl24/SAGE-9B-LoRA) | Orchestrator LoRA for `Qwen/Qwen3.5-9B` | Research use |
| [SAGE-SFT-8K](https://huggingface.co/datasets/yujl24/SAGE-SFT-8K) | 8,121 training trajectories and 16,473 input and tool-generated images | [Terms by source](https://huggingface.co/datasets/yujl24/SAGE-SFT-8K/blob/main/LICENSE.md) |

Load the adapter on its matching base model and serve it as the orchestrator. The subagent uses the frozen base model. Each model card gives the PEFT configuration, the configuration used for SGLang serving and the weight checksum.

## Quick start

The evaluator runs on Linux with Python 3.10 or later. The tests start a local server with fixed model replies and a real Jupyter kernel. They exercise delegation, inspect image pixels and verify the saved answers.

```bash
git clone https://github.com/VoyageWang/SAGE.git
cd SAGE
python -m pip install -e .
python -m unittest discover -s tests -v
```

To run SAGE with live models, start OpenAI-compatible chat-completions services for the orchestrator, subagent and verifier. The example assumes that port 8006 serves the 9B adapter as `sage-9b` and the frozen base as `qwen3.5-9b`. Port 8004 serves the Qwen3.5-27B verifier in instruct mode. Substitute the aliases and ports registered on your servers.

```bash
REASONING_API_KEY=dummy python -m sage b2 --profile aaai27 \
  --orchestrator-model sage-9b --orchestrator-endpoint http://localhost:8006/v1 \
  --subagent-model qwen3.5-9b --subagent-endpoint http://localhost:8006/v1 \
  --verifier-model qwen3.5-27b --verifier-endpoint http://localhost:8004/v1 \
  --input-file examples/questions.jsonl --image-folder examples \
  --num-workers 1 --output-dir runs/blue-square
```

The example asks for the color of the central square. Inspect `runs/blue-square/square/final_result.json` for the answer and verifier score. The same directory contains `orchestrator_history.json` and the subagent traces under `subtask_*/`. The run-level `config.json` records the resolved settings. Use `--skip-completed` to resume a run with the same configuration. [Example question and image](examples/)

The placeholder key works with a local service configured to accept it. For authenticated services, set `REASONING_API_KEY` and `VERIFIER_API_KEY`. The Jupyter kernel runs model-generated Python with the permissions of the evaluator process, so live evaluations should use a dedicated environment.

## How delegation works

In the example below, the question asks about lettering on the blue side of a boat. The orchestrator routes a crop-and-read subtask. The subagent enlarges the lettering and reports its color, giving the orchestrator the evidence needed to answer.

<a href="assets/delegation-example.png"><img src="assets/delegation-example.png" width="680" alt="Figure 1 from the paper. A subagent crops and enlarges the lettering on a boat, identifies it as red and returns the evidence to the orchestrator."></a>

`Orchestrator.run` manages the planning loop. A delegation carries the instruction, selected skill, original images and any evidence passed from earlier subtasks. The subagent keeps the local tool history and returns a report with an optional evidence image. [Orchestrator](sage/orchestration/controller.py) · [Subagent](sage/orchestration/subagent.py) · [Delegation and result formats](sage/orchestration/protocol.py)

The release includes 10 skill cards and 13 executable components. A2 routes at the question level. B2 selects a card for each delegation and gives the subagent access to the skill library. [Routing guide](sage/skills/META_SKILL.md) · [Skill selection](sage/library.py) · [Action parser](sage/orchestration/actions.py) · [Conversation history](sage/orchestration/conversation.py)

## Evaluation and reproduction

| Command | Configuration |
| --- | --- |
| `python -m sage direct` | A single vision-language model answers directly |
| `python -m sage a1` | A single agent uses a Python interpreter |
| `python -m sage a2` | A single agent uses Python and a skill selected for the question |
| `python -m sage b1` | An orchestrator delegates to a tool-using subagent |
| `python -m sage b2` | The SAGE orchestrator selects a skill for each delegation |

Append `--help` to a command for its arguments. The `sage-vision` entry point exposes the same commands. Single-agent runs accept `--model` and `--endpoint` and read the verifier settings from `VERIFIER_MODEL_NAME` and `VERIFIER_END_POINT`.

For a custom benchmark, supply a JSON or JSONL manifest with `doc_id`, `problem`, `solution` and an ordered `images` list. Each `doc_id` must be unique, and image paths resolve against `--image-folder`. To evaluate V* Bench in its standard layout, use `--bench vstar --image-folder /path/to/benchmarks`.

Select `--profile aaai27` for the decoding settings in the supplement. The default `reference` profile preserves the original evaluator settings.

| Setting | `aaai27` | `reference` |
| --- | --- | --- |
| Orchestrator temperature / presence penalty | 0.6 / 0.0 | 1.0 / 1.5 |
| Subagent temperature / presence penalty | 0.6 / 0.0 | 0.6 / 0.0 |
| Verifier | Qwen3.5-27B, greedy, thinking disabled | Configurable Qwen3.5-4B fallback |
| Turn budgets | 5 orchestrator turns, 5 delegations, 15 subagent turns | Same |

The paper reports AVG@8, the mean accuracy over eight independent runs on the same questions. The two released weight files match the archived `sft762` adapters byte for byte. The exact checkpoint for each of the eight runs behind the paper’s averages has yet to be verified.

## Training data and skill construction

Install the Hugging Face tools to download the 9B adapter and the complete corpus.

```bash
python -m pip install "huggingface_hub>=1" "datasets>=4" pillow
hf download yujl24/SAGE-9B-LoRA --local-dir checkpoints/sage-9b
hf download yujl24/SAGE-SFT-8K --repo-type dataset --local-dir data/sage-sft-8k
```

To work with a single source, load its `train` split. The configurations are `codevision-sft`, `codevision-rl` and `visualprobe-train`. This example caches the CodeVision-SFT subset locally.

```python
from datasets import load_dataset

train = load_dataset("yujl24/SAGE-SFT-8K", "codevision-sft", split="train")
example = train[0]
print(example["messages"][1]["content"])
print(example["images"][0].size)
```

Each record includes the ordered conversation, input and tool images, upstream sample ID and original training row. Four OCR trajectories are marked `contact_redacted`. The paper trained the orchestrators for three epochs with LoRA rank 64, alpha 128, an effective batch size of 32, 24K-token sequences, a learning rate of `1e-4`, cosine decay and 5% warmup. [Training data and source index](https://huggingface.co/datasets/yujl24/SAGE-SFT-8K)

Use `python -m sage skills` for skill induction and refinement. Its commands include `train-skills-free` for open-vocabulary discovery, `refine-from-rollouts` for refinement from execution traces and `train-stage-b-steps` for step-level training. Install the `training` extra for Parquet inputs. A2 and B2 accept `--skill-library PATH` for a custom library.

```bash
python -m pip install -e '.[training]'
python -m sage skills train-skills --help
python -m sage skills build-meta --output /tmp/sage-meta.md
```

## Citation

```bibtex
@inproceedings{wang2027sage,
  title     = {Skill-routed Agentic Delegation for Tool-integrated Visual Reasoning},
  author    = {Wang, Yuji and Yu, Jilin and Wang, Xiaoyu and Zhu, Tianrui and
               Dong, Jiajun and Hu, Teng and Liu, Yi and Yu, Dianhai and Tang, Yansong},
  booktitle = {Forty-First AAAI Conference on Artificial Intelligence},
  year      = {2027},
  url       = {https://openreview.net/forum?id=ImpNFzIFC1}
}
```

## License and attribution

The SAGE authors release their software under MIT. The repository retains attribution and terms for code incorporated from XSkill and verl. The adapter and dataset terms are listed with the resources above. [MIT License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
