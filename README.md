<h1 align="center">SAGE</h1>

<p align="center">
  <strong>Skill-routed Agentic Delegation for Tool-integrated Visual Reasoning</strong><br>
  AAAI-27 Main Technical Track
</p>

<p align="center">
  <a href="https://voyagewang.github.io/">Yuji&nbsp;Wang</a>, <a href="https://github.com/576469377">Jilin&nbsp;Yu</a>, Xiaoyu&nbsp;Wang, Tianrui&nbsp;Zhu, Jiajun&nbsp;Dong, Teng&nbsp;Hu, Yi&nbsp;Liu, Dianhai&nbsp;Yu and Yansong&nbsp;Tang
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=ImpNFzIFC1"><img height="24" alt="Paper on OpenReview" src="https://img.shields.io/badge/Paper-OpenReview-436781?style=flat-square&amp;labelColor=283C45"></a>
  <a href="https://huggingface.co/yujl24/SAGE-4B-LoRA"><img height="24" alt="4B LoRA on Hugging Face" src="https://img.shields.io/badge/Model-4B%20LoRA-287668?style=flat-square&amp;logo=huggingface&amp;logoColor=FFD166&amp;labelColor=283C45"></a>
  <a href="https://huggingface.co/yujl24/SAGE-9B-LoRA"><img height="24" alt="9B LoRA on Hugging Face" src="https://img.shields.io/badge/Model-9B%20LoRA-287668?style=flat-square&amp;logo=huggingface&amp;logoColor=FFD166&amp;labelColor=283C45"></a>
  <a href="https://huggingface.co/datasets/yujl24/SAGE-SFT-8K"><img height="24" alt="SAGE-SFT-8K on Hugging Face" src="https://img.shields.io/badge/Data-SAGE--SFT--8K-94611F?style=flat-square&amp;logo=huggingface&amp;logoColor=FFD166&amp;labelColor=283C45"></a>
</p>

<p align="center"><a href="#quick-start">Quick start</a> · <a href="#paper-results">Paper results</a> · <a href="#citation">Citation</a></p>

SAGE answers visual questions by delegating inspection steps. An orchestrator chooses a skill, such as object counting or image rotation, and sends a subagent the instruction and relevant images. The subagent runs Python in its own context and returns a short report with an optional evidence image. The orchestrator uses that evidence to answer or choose its next subtask.

[![Figure 3. Visual skills are learned from trajectories, routed to subagents at inference time and used to collect training data for the orchestrator.](assets/sage-pipeline.png)](assets/sage-pipeline.png)

*Figure 3 from the paper. The left panel follows a skill from induction through refinement. The upper right shows one delegation. The lower right shows how successful trajectories become supervised training examples.*

## Models and training data

| Download | Contents | Terms |
| --- | --- | --- |
| [SAGE-4B-LoRA](https://huggingface.co/yujl24/SAGE-4B-LoRA) | Orchestrator adapter for `Qwen/Qwen3.5-4B` | Research use |
| [SAGE-9B-LoRA](https://huggingface.co/yujl24/SAGE-9B-LoRA) | Orchestrator adapter for `Qwen/Qwen3.5-9B` | Research use |
| [SAGE-SFT-8K](https://huggingface.co/datasets/yujl24/SAGE-SFT-8K) | 8,121 training trajectories with 16,473 input and tool-generated images | [Terms by source](https://huggingface.co/datasets/yujl24/SAGE-SFT-8K/blob/main/LICENSE.md) |

Attach the adapter to its matching base model and serve it as the orchestrator. The subagent uses a frozen base model. Each model card lists the PEFT targets, SGLang serving configuration and weight checksum.

<details>
<summary><strong>Download the weights and inspect a training example</strong></summary>

```bash
python -m pip install "huggingface_hub>=1" "datasets>=4" pillow
hf download yujl24/SAGE-9B-LoRA --local-dir checkpoints/sage-9b
hf download yujl24/SAGE-SFT-8K --repo-type dataset --local-dir data/sage-sft-8k
```

To read one source, load its `train` split. The example caches the 1,631 CodeVision-SFT trajectories. The other configurations are `codevision-rl` and `visualprobe-train`.

```python
from datasets import load_dataset

train = load_dataset("yujl24/SAGE-SFT-8K", "codevision-sft", split="train")
example = train[0]
print(example["messages"][1]["content"])
print(example["images"][0].size)
```

Each trajectory includes the ordered conversation and images, its upstream sample ID and its position in the training manifest. The `contact_redacted` field marks four OCR trajectories with edited contact details. [Dataset fields and source index](https://huggingface.co/datasets/yujl24/SAGE-SFT-8K)

</details>

## Quick start

On Linux with Python 3.10 or later, install the project and run the local workflow tests.

```bash
git clone https://github.com/VoyageWang/SAGE.git
cd SAGE
python -m pip install -e .
python -m unittest discover -s tests -v
```

The bundled question asks for the color of a square. The tests use fixed model replies and a live Jupyter kernel to inspect its pixels and check the answer, `blue`. [Example input](examples/questions.jsonl)

<details>
<summary><strong>Run the blue-square example with served models</strong></summary>

Start OpenAI-compatible chat-completions services for the orchestrator, subagent and verifier. In this example, port 8006 serves the 9B LoRA as `sage-9b` and the frozen base as `qwen3.5-9b`. Port 8004 serves Qwen3.5-27B in instruct mode. Use the model aliases and ports registered on your servers.

```bash
REASONING_API_KEY=dummy python -m sage b2 --profile aaai27 \
  --orchestrator-model sage-9b --orchestrator-endpoint http://localhost:8006/v1 \
  --subagent-model qwen3.5-9b --subagent-endpoint http://localhost:8006/v1 \
  --verifier-model qwen3.5-27b --verifier-endpoint http://localhost:8004/v1 \
  --input-file examples/questions.jsonl --image-folder examples \
  --num-workers 1 --output-dir runs/blue-square
```

For authenticated services, set `REASONING_API_KEY` and `VERIFIER_API_KEY`. Run the Jupyter kernel in a dedicated environment with the OS permissions appropriate for model-generated Python.

Open `runs/blue-square/square/final_result.json` for the answer and verifier score. The same directory holds `orchestrator_history.json` and the `subtask_*/` traces. The run-level `config.json` records the settings. Use `--skip-completed` to resume the same configuration.

</details>

## Paper results

With the orchestrator fixed at 4B, increasing the subagent from 9B to 27B improved accuracy across all ten benchmark settings in the paper. The largest gain was on VisualProbe Easy, from **70.5% to 77.4%**. Tables 1 and 2 report mean accuracy over eight independent runs (AVG@8). [Paper](https://openreview.net/forum?id=ImpNFzIFC1)

<p align="center"><a href="assets/subagent-scaling.png"><img width="720" src="assets/subagent-scaling.png" alt="Accuracy gains in percentage points across ten benchmarks for a fixed 4B orchestrator. Gains range from 2.0 on V* Bench and ZoomBench to 6.9 on VisualProbe Easy. The full scores follow."></a></p>

<details>
<summary><strong>Accuracy for all four orchestrator and subagent pairs</strong></summary>

Column headers give orchestrator size / subagent size. Each score is AVG@8 accuracy in percent.

| Benchmark | 4B / 9B | 4B / 27B | 9B / 9B | 9B / 27B |
| --- | ---: | ---: | ---: | ---: |
| V* Bench | 94.0 | 96.0 | 93.7 | 95.6 |
| HR-Bench 4K | 86.6 | 89.2 | 88.3 | 89.9 |
| HR-Bench 8K | 85.1 | 88.2 | 85.0 | 88.2 |
| ZoomBench | 67.3 | 69.3 | 66.8 | 69.8 |
| VisualProbe Easy | 70.5 | 77.4 | 71.5 | 77.2 |
| VisualProbe Medium | 57.3 | 62.0 | 58.0 | 63.9 |
| VisualProbe Hard | 50.6 | 56.3 | 48.5 | 60.1 |
| MVToolBench | 52.9 | 57.3 | 53.5 | 58.3 |
| ChartQAPro | 59.8 | 62.2 | 60.7 | 63.3 |
| TIR-Bench | 33.9 | 39.5 | 35.3 | 39.9 |

</details>

## How delegation works

In Figure 1, the question asks about lettering on the blue side of a boat. The orchestrator sends a crop-and-read instruction. The subagent enlarges the lettering and reports that it is red.

<p align="center"><a href="assets/delegation-example.png"><img width="640" src="assets/delegation-example.png" alt="Figure 1. A subagent crops and enlarges the side of a boat, then returns the text color and the crop to the orchestrator."></a></p>

Follow a question from `Orchestrator.run` through the handoff to the subagent and back. The handoff carries the instruction, skill and relevant images. The subagent keeps its tool history and returns the evidence the orchestrator will see on the next turn. [Planning loop](sage/orchestration/controller.py) · [Handoff format](sage/orchestration/protocol.py) · [Subagent execution](sage/orchestration/subagent.py)

## Evaluation and reproduction

| Command | Configuration |
| --- | --- |
| `python -m sage direct` | Direct answer from one vision-language model |
| `python -m sage a1` | Single agent with a Python interpreter |
| `python -m sage a2` | Single agent with a skill selected for the question |
| `python -m sage b1` | Orchestrator with a tool-using subagent |
| `python -m sage b2` | SAGE with a skill selected for each delegation |

Use `--profile aaai27` with B1 or B2 for the paper’s decoding settings. The `sage-vision` entry point accepts the same commands. Append `--help` to inspect the arguments for a run.

<details>
<summary><strong>Benchmark inputs and decoding profiles</strong></summary>

A JSON or JSONL question manifest takes a unique `doc_id`, a `problem`, a `solution` and an ordered `images` list. Image paths resolve against `--image-folder`. For V* Bench in its standard layout, pass `--bench vstar --image-folder /path/to/benchmarks`. Single-agent runs use `--model` and `--endpoint` and read the verifier from `VERIFIER_MODEL_NAME` and `VERIFIER_END_POINT`.

| Setting | `aaai27` | `reference` (CLI default) |
| --- | --- | --- |
| Orchestrator temperature / presence penalty | 0.6 / 0.0 | 1.0 / 1.5 |
| Subagent temperature / presence penalty | 0.6 / 0.0 | 0.6 / 0.0 |
| Verifier | Qwen3.5-27B, greedy, thinking disabled | Configurable Qwen3.5-4B fallback |

Both profiles allow five orchestrator turns, five delegations and fifteen subagent turns per delegation.

</details>

## Training data and skill construction

The library contains 10 skill cards and 13 executable components. A2 matches a card to the question. In B2, each subagent receives the card selected for its subtask and can import helpers from across the library. Pass `--skill-library PATH` to use your own library. [Skill cards and routing guide](sage/skills/META_SKILL.md) · [Skill selection](sage/library.py)

<details>
<summary><strong>Orchestrator training settings and skill refinement commands</strong></summary>

The paper trained the orchestrators for three epochs with LoRA rank 64, alpha 128, an effective batch size of 32, 24K-token sequences, a learning rate of `1e-4`, cosine decay and 5% warmup. The subagent weights were frozen. [Training trajectories](https://huggingface.co/datasets/yujl24/SAGE-SFT-8K)

The `skills` CLI supports open-vocabulary discovery (`train-skills-free`), refinement from execution traces (`refine-from-rollouts`) and step-level training (`train-stage-b-steps`). Install the `training` extra to read Parquet inputs.

```bash
python -m pip install -e '.[training]'
python -m sage skills train-skills --help
python -m sage skills build-meta --output /tmp/sage-meta.md
```

[Skill construction code](sage/skill_creation/) · [Action parser](sage/orchestration/actions.py) · [Conversation history](sage/orchestration/conversation.py)

</details>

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

The SAGE authors license their code under MIT. The visual runtime incorporates code from XSkill and verl. [MIT License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
