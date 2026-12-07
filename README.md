<h3 align="center"><a name="sage"></a>🧭&nbsp;SAGE · Skill-Routed Agentic Delegation for Tool-Integrated Visual Reasoning</h3>

<p align="center">AAAI-27 Main Technical Track</p>

<p align="center">
  <a href="https://voyagewang.github.io/">Yuji&nbsp;Wang</a><sup>*</sup>, <a href="https://github.com/576469377">Jilin&nbsp;Yu</a><sup>*</sup>, <a href="https://huggingface.co/Kira-wang">Xiaoyu&nbsp;Wang</a><sup>*</sup>,
  <a href="https://xilluill.github.io/">Tianrui&nbsp;Zhu</a>, <a href="https://github.com/ChrisDong-THU">Jiajun&nbsp;Dong</a>, Teng&nbsp;Hu,
  <a href="https://liuyi.ai/">Yi&nbsp;Liu</a>, <a href="https://orcid.org/0000-0002-0163-2603">Dianhai&nbsp;Yu</a> and <a href="https://andytang15.github.io/">Yansong&nbsp;Tang</a><sup>†</sup><br>
  <sup>*</sup> Equal contribution &nbsp;·&nbsp; <sup>†</sup> Corresponding author
</p>

<p align="center">
  <img height="24" alt="arXiv preprint coming soon" src="https://img.shields.io/badge/arXiv-Coming%20soon-B31B1B?style=flat-square&amp;labelColor=283C45">
  <a href="https://huggingface.co/yujl24/SAGE-4B"><img height="24" alt="SAGE-4B on Hugging Face" src="https://img.shields.io/badge/Model-SAGE--4B-287668?style=flat-square&amp;logo=huggingface&amp;logoColor=FFD166&amp;labelColor=283C45"></a>
  <a href="https://huggingface.co/yujl24/SAGE-9B"><img height="24" alt="SAGE-9B on Hugging Face" src="https://img.shields.io/badge/Model-SAGE--9B-287668?style=flat-square&amp;logo=huggingface&amp;logoColor=FFD166&amp;labelColor=283C45"></a>
  <a href="https://huggingface.co/datasets/yujl24/SAGE-SFT-8K"><img height="24" alt="SAGE-SFT-8K on Hugging Face" src="https://img.shields.io/badge/Data-SAGE--SFT--8K-94611F?style=flat-square&amp;logo=huggingface&amp;logoColor=FFD166&amp;labelColor=283C45"></a>
</p>

<p align="center">
  <a href="#how-delegation-works">🖼️&nbsp;Visual&nbsp;example</a> &nbsp;
  <a href="#quick-start">🚀&nbsp;Quick&nbsp;start</a> &nbsp;
  <a href="#paper-results">📊&nbsp;Results</a> &nbsp;
  <a href="#citation">📝&nbsp;Citation</a>
</p>

SAGE answers visual questions by routing subtasks to a tool-using subagent. For each inspection, the orchestrator selects a skill, such as counting objects or reading a cropped region, and sends the relevant images. The subagent runs Python in its own context and returns a finding with an optional evidence image. The orchestrator uses that evidence to answer the question or plan its next inspection.

[![Figure 3. Visual skills are learned from trajectories, routed to subagents at inference time and used to collect training data for the orchestrator.](assets/sage-pipeline.png)](assets/sage-pipeline.png)

*Figure 3. SAGE learns visual skills from agent trajectories (left), routes a skill with each delegation (upper right), and selects successful trajectories to train the orchestrator (lower right).*

## <a name="models-and-training-data"></a>📦 Models and training data

| Download | Contents | Terms |
| --- | --- | --- |
| [SAGE-4B](https://huggingface.co/yujl24/SAGE-4B) | Full BF16 orchestrator based on Qwen3.5-4B, with tokenizer and visual processor | Research use |
| [SAGE-9B](https://huggingface.co/yujl24/SAGE-9B) | Full BF16 orchestrator based on Qwen3.5-9B, with tokenizer and visual processor | Research use |
| [SAGE-SFT-8K](https://huggingface.co/datasets/yujl24/SAGE-SFT-8K) | 8,121 training trajectories with 16,473 input and tool-generated images | [Terms by source](https://huggingface.co/datasets/yujl24/SAGE-SFT-8K/blob/main/LICENSE.md) |

Load either checkpoint directly in Transformers or serve it as the orchestrator. The subagent uses a separate, frozen Qwen3.5 model. Each model repository also includes the original training weights in its `adapter/` directory for PEFT or adapter serving. [4B adapter files](https://huggingface.co/yujl24/SAGE-4B/tree/main/adapter) · [9B adapter files](https://huggingface.co/yujl24/SAGE-9B/tree/main/adapter)

<details>
<summary><strong>Download the weights and inspect a training example</strong></summary>

```bash
python -m pip install "huggingface_hub>=1" "datasets>=4" pillow
hf download yujl24/SAGE-9B --local-dir checkpoints/sage-9b
hf download yujl24/SAGE-SFT-8K --repo-type dataset --local-dir data/sage-sft-8k
```

Read the first example from CodeVision-SFT. Hugging Face Datasets caches this split on first use. The other configurations are `codevision-rl` and `visualprobe-train`.

```python
from datasets import load_dataset

train = load_dataset("yujl24/SAGE-SFT-8K", "codevision-sft", split="train")
example = train[0]
print(example["messages"][1]["content"])
print(example["images"][0].size)
```

Each trajectory includes the conversation, its images in turn order, the upstream sample ID and its position in the training manifest. [Dataset fields and source index](https://huggingface.co/datasets/yujl24/SAGE-SFT-8K)

</details>

## <a name="quick-start"></a>🚀 Quick start

On Linux with Python 3.10 or later, install the project and run the local workflow tests.

```bash
git clone https://github.com/VoyageWang/SAGE.git
cd SAGE
python -m pip install -e .
python -m unittest discover -s tests -v
```

The bundled example asks for the color of a square. The tests use fixed model replies and a live Jupyter kernel to read its center pixel and check the answer, `blue`. [Example input](examples/questions.jsonl)

<details>
<summary><strong>Run the blue-square example with served models</strong></summary>

With SGLang installed, start the full orchestrator on port 8006.

```bash
python -m sglang.launch_server --model-path yujl24/SAGE-9B --port 8006
```

On separate GPU allocations, serve the frozen subagent `Qwen/Qwen3.5-9B` on port 8007 and the verifier `Qwen/Qwen3.5-27B` in instruct mode on port 8004. The CLI connects the three OpenAI-compatible endpoints.

```bash
REASONING_API_KEY=dummy python -m sage b2 --profile aaai27 \
  --orchestrator-model yujl24/SAGE-9B --orchestrator-endpoint http://localhost:8006/v1 \
  --subagent-model Qwen/Qwen3.5-9B --subagent-endpoint http://localhost:8007/v1 \
  --verifier-model Qwen/Qwen3.5-27B --verifier-endpoint http://localhost:8004/v1 \
  --input-file examples/questions.jsonl --image-folder examples \
  --num-workers 1 --output-dir runs/blue-square
```

For authenticated services, set `REASONING_API_KEY` and `VERIFIER_API_KEY`. Run the CLI in a dedicated environment for the subagent’s Python code.

Open `runs/blue-square/square/final_result.json` for the answer and verifier score. The same directory holds `orchestrator_history.json` and the `subtask_*/` traces. The run-level `config.json` records the settings. Use `--skip-completed` to resume the same configuration.

</details>

## <a name="paper-results"></a>📊 Paper results

Tables 1 and 2 report mean accuracy (%) over eight independent runs (AVG@8). Each column names the trained orchestrator first and the frozen subagent second.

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

## <a name="how-delegation-works"></a>🖼️ How delegation works

Figure 1 asks what color the lettering is on the blue side of a boat. The orchestrator delegates a crop-and-read task. The subagent enlarges the lettering and returns the answer, **red**, with the crop that supports it.

<p align="center"><a href="assets/delegation-example.png"><img width="640" src="assets/delegation-example.png" alt="Figure 1. A subagent crops and enlarges the side of a boat, then returns the text color and the crop to the orchestrator."></a></p>

`Orchestrator.run` sends the instruction, skill and images to the subagent. The subagent keeps its tool history in its own context and returns the evidence for the next planning turn. [Planning loop](sage/orchestration/controller.py) · [Handoff format](sage/orchestration/protocol.py) · [Subagent execution](sage/orchestration/subagent.py)

## <a name="evaluation-and-reproduction"></a>🧪 Evaluation and reproduction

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

## <a name="training-data-and-skill-construction"></a>🧩 Training data and skill construction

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

## <a name="citation"></a>📝 Citation

```bibtex
@inproceedings{wang2027sage,
  title     = {Skill-Routed Agentic Delegation for Tool-Integrated Visual Reasoning},
  author    = {Wang, Yuji and Yu, Jilin and Wang, Xiaoyu and Zhu, Tianrui and
               Dong, Jiajun and Hu, Teng and Liu, Yi and Yu, Dianhai and Tang, Yansong},
  booktitle = {Forty-First AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## <a name="license-and-attribution"></a>📄 License and attribution

The SAGE authors license their code under MIT. The visual runtime incorporates code from XSkill and verl. [MIT License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
