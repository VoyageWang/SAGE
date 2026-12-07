# SAGE

**Skill-routed Agentic Delegation for Tool-integrated Visual Reasoning**, AAAI-27 Main Technical Track. [Paper on OpenReview](https://openreview.net/forum?id=ImpNFzIFC1)

Yuji Wang, Jilin Yu, Xiaoyu Wang, Tianrui Zhu, Jiajun Dong, Teng Hu, Yi Liu, Dianhai Yu and Yansong Tang.

SAGE uses a visual orchestrator to delegate subtasks to a tool-using subagent. The orchestrator selects a skill for each delegation. The subagent receives its skill card, runs Python against the image, and returns its observations. The conference library contains 10 skill cards and 13 executable components. [Routing guide](sage/skills/META_SKILL.md)

## Models and training data

| Artifact | What to download |
| --- | --- |
| [SAGE-4B-LoRA](https://huggingface.co/yujl24/SAGE-4B-LoRA) | The 4B orchestrator adapter for `Qwen/Qwen3.5-4B` |
| [SAGE-9B-LoRA](https://huggingface.co/yujl24/SAGE-9B-LoRA) | The 9B orchestrator adapter for `Qwen/Qwen3.5-9B` |
| [SAGE-SFT-8K](https://huggingface.co/datasets/yujl24/SAGE-SFT-8K) | 8,121 orchestrator training trajectories with 16,473 input and tool-generated images, grouped by source |

Install the Hub client and Datasets to download the artifacts and run the example below.

```bash
python -m pip install "huggingface_hub>=1" "datasets>=4" pillow
hf download yujl24/SAGE-9B-LoRA --local-dir checkpoints/sage-9b
hf download yujl24/SAGE-SFT-8K --repo-type dataset --local-dir data/sage-sft-8k
```

Attach the adapter to the matching base model when starting the orchestrator's model server. Use the frozen base model for the subagent. To load one source of training trajectories with Hugging Face Datasets, select `codevision-sft`, `codevision-rl` or `visualprobe-train`.

```python
from datasets import load_dataset

rows = load_dataset("yujl24/SAGE-SFT-8K", "codevision-rl", split="train", streaming=True)
sample = next(iter(rows))
print(sample["messages"][1]["content"])
```

Each trajectory contains its source ID, original training row and ordered images. Four OCR examples have contact details redacted in the public copy. Their `contact_redacted` field is true.

## Get started

Run these commands from this directory in a Python 3.10+ environment on Linux.

```bash
python -m pip install -e .
python -m sage --help
python -m unittest discover -s tests -v
```

The workflow tests use a generated image and a local server with fixed replies. They start a real Jupyter kernel, read image pixels, import a routed skill component and check the saved results. The interpreter executes Python with the OS permissions of the evaluation process. Run live evaluations in a dedicated environment appropriate for model-generated code.

| Command | Configuration |
| --- | --- |
| `python -m sage direct` | Single vision model answers the question directly |
| `python -m sage a1` | Single agent with a Python interpreter |
| `python -m sage a2` | A1 with question-level routing to the bundled skill library |
| `python -m sage b1` | Orchestrator and tool-using subagent |
| `python -m sage b2` | Orchestrator and subagent with per-delegation skill selection |
| `python -m sage skills` | Skill induction, rollout refinement and evaluation utilities |

Append `--help` to a command for its full options. Installing the project also creates the `sage-vision` command.

## Follow a delegation in the code

Start at `Orchestrator.run` to follow one question. The planner emits an answer or a delegation. A delegation carries its instruction, selected skill, original images and any evidence passed from earlier subtasks. The worker runs its own conversation and returns an observation with an optional evidence image for the next planner turn. [Orchestrator](sage/orchestration/controller.py) · [Worker](sage/orchestration/subagent.py) · [Handoff and result formats](sage/orchestration/protocol.py)

The skill library exposes two routing decisions. A2 matches the question and installs that card's helpers. In B2 the planner selects the card for each delegation. The worker sees that card in its prompt and can import helpers from across the library. The action parser checks model replies, and the conversation record tracks tool observations and which reasoning was visible on each turn. [Skill selection](sage/library.py) · [Action parser](sage/orchestration/actions.py) · [Conversation record](sage/orchestration/conversation.py)

## Run the two-role model

Start OpenAI-compatible chat-completions services for the orchestrator, subagent and verifier. The example assumes that one 9B service exposes the orchestrator LoRA as `sage-9b` and the frozen base model as `qwen3.5-9b`. The verifier service exposes Qwen3.5-27B in instruct mode. Substitute the model aliases and ports registered on your servers.

```bash
REASONING_API_KEY=dummy python -m sage b2 --profile aaai27 \
  --orchestrator-model sage-9b --orchestrator-endpoint http://localhost:8006/v1 \
  --subagent-model qwen3.5-9b --subagent-endpoint http://localhost:8006/v1 \
  --verifier-model qwen3.5-27b --verifier-endpoint http://localhost:8004/v1 \
  --input-file examples/questions.jsonl --image-folder examples \
  --num-workers 1 --output-dir runs/blue-square
```

The placeholder key is suitable for a local service configured to accept it. Services that require authentication read the role credentials from `REASONING_API_KEY` and `VERIFIER_API_KEY`. For a single-agent run, supply `--model` and `--endpoint` and configure the verifier through `VERIFIER_MODEL_NAME` and `VERIFIER_END_POINT`.

Supply a JSON array or JSONL question manifest. Each record has a unique `doc_id`, a `problem`, a `solution`, and an `images` list. Image paths are relative to `--image-folder`. For V* Bench in the standard layout, replace the two input arguments with `--bench vstar --image-folder /path/to/benchmarks`. Supply your own manifest for other layouts. [Example record](examples/questions.jsonl)

Delegation runs save the resolved settings in `config.json` and, for each question, the answer and verifier score in `final_result.json`, the orchestrator history in `orchestrator_history.json`, and subagent traces under `subtask_*/`. Use a separate output directory for each run. Use `--skip-completed` to resume the same configuration.

## Reproduce the conference settings

The delegation CLI supports two decoding profiles. The default `reference` preserves the archived evaluator. Select `--profile aaai27` for the parameters reported in the supplement. The model alias for the conference verifier defaults to `qwen3.5-27b` and can be changed with `--verifier-model`.

| Setting | `reference` defaults | `aaai27` defaults |
| --- | --- | --- |
| Orchestrator temperature / presence penalty | 1.0 / 1.5 | 0.6 / 0.0 |
| Subagent temperature / presence penalty | 0.6 / 0.0 | 0.6 / 0.0 |
| Verifier | Qwen3.5-4B fallback, configurable | Qwen3.5-27B, greedy, thinking disabled |
| Turn budgets | 5 orchestrator turns, 5 delegations, 15 subagent turns | Same |

The paper reports AVG@8, the arithmetic mean of the accuracies of eight independent runs on the same question set. The verifier compares each final answer to its reference. Both published adapter weight files match the archived `sft762` weights byte for byte. The available run records have yet to establish which checkpoint hash produced each of the eight scores. Reproducing a table entry requires the benchmark images, serving weights, verifier and eight complete runs.

## Skills and training

The bundled cards, routing guide and components live in `sage/skills/`. Pass `--skill-library PATH` to A2 or B2 to use an alternative library. The `skills` command includes `train-skills-free` for open-vocabulary skill discovery, `refine-from-rollouts` and `train-stage-b-steps`. Install the `training` extra with `python -m pip install -e '.[training]'` to read parquet inputs. To inspect the deterministic rendering of a routing guide, use a separate output file.

```bash
python -m sage skills build-meta --output /tmp/sage-meta.md
python -m sage skills train-skills --help
```

The paper trained the 4B and 9B orchestrator adapters on 8,121 filtered delegation trajectories with LoRA rank 64 and alpha 128. The subagent was frozen. Training ran for three epochs with an effective batch size of 32, 24K-token sequences, a learning rate of 1e-4, cosine decay and 5% warmup. [Training data and source index](https://huggingface.co/datasets/yujl24/SAGE-SFT-8K)

## License

The SAGE authors release their software under the MIT License. The repository retains notices for incorporated software. The model cards specify research-use terms for the adapters, and the dataset card lists the license for each source. [MIT License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
