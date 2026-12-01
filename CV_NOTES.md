# CV entry (only use this once the project is built, pushed and understood)

**Agent Eval Harness — LLM Agent Evaluation & Regression Pipeline**  2026
- Built an evaluation pipeline for a tool-calling LLM agent in **Python, DeepEval and LiteLLM**,
  scoring both final responses and agent trajectories (tool recall, precision and ordering).
- Implemented a **custom DeepEval trajectory metric** with safety checks that hard-fail
  forbidden actions (e.g. refunds that skip the eligibility check).
- Benchmarked **multiple LLMs (OpenAI, Anthropic, Ollama)** on the same dataset, comparing
  pass rate, safety violations and latency.
- Built a **GitHub Actions regression gate** that runs the eval suite on every pull request in
  **Docker**, posts a baseline diff as a PR comment and blocks merges on regression.

**Technologies:** Python, DeepEval, LiteLLM, pytest, Docker, GitHub Actions

Replace the placeholder numbers with real ones once real models have been run, e.g.
"compared 3 models across 30 test cases; caught a 33% pass-rate drop from a prompt change".
