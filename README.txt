# AgentChaos

AgentChaos injects faults into LLM API responses at runtime to test agent system robustness. This artifact contains the code and data for the paper "AgentChaos: Chaos Engineering for Agent Systems via Programmatic Fault Injection".

## 1. Install the environment

```bash
uv sync --frozen
cp scripts/.env.example scripts/.env
```

Add an OpenAI-compatible endpoint to [`scripts/.env`](scripts/.env.example).

```bash
GPT_OPENAI_MODEL=gpt-5.2-chat
GPT_OPENAI_BASE_URL=https://example.com/v1
GPT_OPENAI_API_KEY=your-api-key
GPT_MAX_WORKERS=4
```

## 2. Download the data

[`datasets/data`](datasets/data) includes [HumanEval](datasets/data/HumanEval.json), [HumanEval+](datasets/data/HumanEval+.json), [MBPP](datasets/data/MBPP.json), [MBPP+](datasets/data/MBPP+.json), [MMLU-Pro](datasets/data/MMLU-Pro.json), and [MATH-500](datasets/data/MATH.json).

Mini-SE downloads SWE-bench Pro from [ScaleAI/SWE-bench_Pro](https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro). Full Docker evaluation additionally requires the official [SWE-bench_Pro-os](https://github.com/scaleapi/SWE-bench_Pro-os) repository and its Docker images; they are not included in this artifact. All datasets retain their source licenses.

## 3. Reproduce the experiments

Run every command below from [`scripts`](scripts). Configure the `GPT`, `CLAUDE`, `DEEPSEEK`, and `SEED` endpoints in [`scripts/.env`](scripts/.env.example) first.

### 1. Run w/o fault injection and w/ fault injection

Run AutoGen, MAD, MapCoder, EvoMAC, and MAV on [HumanEval](datasets/data/HumanEval.json), [HumanEval+](datasets/data/HumanEval+.json), [MBPP](datasets/data/MBPP.json), [MBPP+](datasets/data/MBPP+.json), [MMLU-Pro](datasets/data/MMLU-Pro.json), and [MATH-500](datasets/data/MATH.json).

```bash
# Run without fault injection
uv run python run_all_method_dataset.py \
  --methods autogen mad mapcoder evomac mav \
  --datasets HumanEval HumanEval+ MBPP MBPP+ MMLU-Pro MATH \
  --models GPT CLAUDE DEEPSEEK SEED \
  --output_dir ../results_all/results_nofault

# Run with fault injection
uv run python run_all_method_dataset.py \
  --methods autogen mad mapcoder evomac mav \
  --datasets HumanEval HumanEval+ MBPP MBPP+ MMLU-Pro MATH \
  --models GPT CLAUDE DEEPSEEK SEED \
  --fault_inject \
  --output_dir ../results_all/results_fault
```

Run Mini-SE on [SWE-bench Pro](https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro). The task repositories are downloaded automatically.

```bash
# Run without fault injection
uv run python run_all_method_dataset.py \
  --methods mini_se \
  --datasets SWE-bench_Pro \
  --swe_max_tasks 300 \
  --models GPT CLAUDE DEEPSEEK SEED \
  --output_dir ../results_all/results_nofault

# Run with fault injection
uv run python run_all_method_dataset.py \
  --methods mini_se \
  --datasets SWE-bench_Pro \
  --swe_max_tasks 300 \
  --models GPT CLAUDE DEEPSEEK SEED \
  --fault_inject \
  --output_dir ../results_all/results_fault
```

### 2. Analyze the results

Raw task records are saved under `results_all`, evaluation CSV files under `results_paper`, and paper tables and figures under `paper_outputs`.

```bash
# Install the SWE-bench Pro evaluator
git clone https://github.com/scaleapi/SWE-bench_Pro-os.git ../SWE-bench_Pro-os && git -C ../SWE-bench_Pro-os checkout 66a831e8104b3205801113bccb255fc523e000b6

# Parse all traces
uv run python parse_trace_all.py --workers 8

# Evaluate all outputs
uv run python run_all_eval.py --base_dir ../results_all --data_dir ../datasets/data --output ../results_paper --workers 8

# Detect faults for RQ3
uv run python fault_detect.py --method both --datasets SWE-bench_Pro --judges GPT CLAUDE DEEPSEEK SEED

# Generate the paper tables and figures
uv run python all_extract.py --force --workers 8
uv run python all_RQ1.py
uv run python all_RQ2.py
uv run python all_RQ3.py
```

[MIT License](LICENSE.txt).