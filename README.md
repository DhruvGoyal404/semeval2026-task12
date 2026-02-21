# Paradise at SemEval-2026 Task 12: Abductive Event Reasoning

**Official repository for Team Paradise's submission to [SemEval-2026 Task 12: Abductive Event Reasoning (AER)](https://semeval.github.io/SemEval2026/tasks.html)**

> Leveraging Instruction-Tuned Large Language Models with Chain-of-Thought Prompting for Abductive Event Reasoning

## Overview

Paradise is a zero-shot chain-of-thought (CoT) prompting system for abductive event reasoning — identifying plausible direct causes of real-world events using retrieved contextual documents. The system uses **Qwen2.5-7B-Instruct** with 4-bit NF4 quantization and requires **no task-specific fine-tuning**.

### Results

| Split | Instances | Score |
|---|---|---|
| Development | 400 | 0.4763 |
| **Test (official)** | **612** | **0.79** |

**Rank: 59 / 221 participating systems**

## Approach

Our system employs a **five-component CoT prompt template**:

1. **Role definition** — Primes the model for abductive reasoning
2. **Task specification** — Explicit instructions for causal analysis
3. **Causal rules** — Four constraints encoding fundamental causality principles
4. **Document context** — Retrieved documents truncated at 4,000 characters
5. **Structured output** — Strict format (`ANSWER: A` or `ANSWER: A,C` or `ANSWER: D`)

### Key Findings

- Document context is the most impactful component (+6.4 pts on dev)
- Chain-of-thought reasoning adds +5.3 pts
- Explicit causal rules contribute +3.1 pts
- Conservative single-label prediction (87.1%) exploits the asymmetric scoring metric

## Repository Structure

```
semeval2026-task12/
├── README.md                         # This file
├── LICENSE                           # MIT License
├── requirements.txt                  # Python dependencies
├── inference.py                      # Main inference pipeline
├── evaluate.py                       # Development set evaluation script
├── prompts/
│   └── cot_prompt_template.txt       # Five-component CoT prompt template
├── notebooks/
│   └── experiment.ipynb              # Full experiment notebook
├── submission/
│   └── submission.jsonl              # Official test set predictions (221 instances)
└── figures/
    └── system_architecture_diagram.png  # System architecture figure
```

## Setup

### Requirements

- Python 3.12+
- CUDA-compatible GPU (minimum ~6 GB VRAM with 4-bit quantization)
- The task dataset files from [SemEval-2026 Task 12 Codabench](https://www.codabench.org/)

### Installation

```bash
git clone https://github.com/DhruvGoyal404/semeval2026-task12.git
cd semeval2026-task12
pip install -r requirements.txt
```

### Data Setup

Download the task data from the official Codabench page and place the following files in a `data/` directory:

```
data/
├── train.jsonl
├── dev.jsonl
├── test.jsonl
└── docs.json
```

> **Note:** The task dataset is not included in this repository as it belongs to the task organizers.

## Usage

### Run Inference on Test Set

```bash
python inference.py --data_dir data/ --split test --output submission/submission.jsonl
```

### Run Inference on Dev Set

```bash
python inference.py --data_dir data/ --split dev --output results/dev_predictions.jsonl
```

### Evaluate Dev Predictions

```bash
python evaluate.py --predictions results/dev_predictions.jsonl --gold data/dev.jsonl
```

## Model Details

| Parameter | Value |
|---|---|
| Model | Qwen2.5-7B-Instruct |
| Quantization | 4-bit NF4 (BitsAndBytes) |
| Memory | ~5.20 GB VRAM |
| Max new tokens | 400 |
| Decoding | Greedy (`do_sample=False`) |
| Input truncation | 4,096 tokens |
| Document char limit | 4,000 characters |
| Compute dtype | FP16 |

### Hardware

All experiments were run on a single **NVIDIA RTX PRO 6000 Blackwell** (95 GB VRAM) via [Vast.ai](https://vast.ai/).

- Development evaluation (400 instances): ~10.8 min (1.6 s/question)
- Test inference (612 instances): ~19.2 min

## Citation

If you use this code or find our work helpful, please cite:

```bibtex
@inproceedings{goyal2026paradise,
    title     = {Paradise at SemEval-2026 Task 12: Leveraging Instruction-Tuned
                 Large Language Models with Chain-of-Thought Prompting for
                 Abductive Event Reasoning},
    author    = {Goyal, Dhruv and Gupta, Ishita and Bedi, Jatin},
    booktitle = {Proceedings of the 20th International Workshop on Semantic
                 Evaluation (SemEval-2026)},
    year      = {2026}
}
```

## Task Reference

```bibtex
@inproceedings{semeval2026task12,
    title     = {SemEval-2026 Task 12: Abductive Event Reasoning},
    author    = {Cao, Pengfei and Chen, Yubo and Yang, Mingxuan and Zhang, Chenlong
                 and Liu, Mingxuan and Liu, Kang and Zhao, Jun},
    booktitle = {Proceedings of the 20th International Workshop on Semantic
                 Evaluation (SemEval-2026)},
    year      = {2026}
}
```

## Authors

- **Dhruv Goyal** — [dhruv621999goyal@gmail.com](mailto:dhruv621999goyal@gmail.com)
- **Ishita Gupta** — [igupta3_be23@thapar.edu](mailto:igupta3_be23@thapar.edu)
- **Jatin Bedi** — [jatin.bedi@thapar.edu](mailto:jatin.bedi@thapar.edu)

Department of Computer Science and Engineering, Thapar Institute of Engineering and Technology, Patiala, Punjab, India

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

## Acknowledgments

- SemEval-2026 Task 12 organizers for the challenging benchmark
- Qwen team at Alibaba Cloud for releasing Qwen2.5-7B-Instruct
- [Vast.ai](https://vast.ai/) for GPU compute infrastructure
