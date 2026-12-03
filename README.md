# agent-reliability-lab

Practical tests, evals and failure experiments for AI agents and RAG systems.

Each experiment is a small, self-contained script you can run on your own task.
It comes with a real run on real models and an honest write-up of what broke.

## Why this exists

Benchmarks and demos tell you how a model does on someone else's task, on a good day.
Production breaks in the places nobody measured: a reply wrapped in a code fence, a prompt edit that fixes one case and breaks three, an instruction hidden inside user content.
This lab measures those failures directly, case by case, so you can see them before your users do.

## Experiments

| # | Experiment | The question it answers | Headline finding |
|---|------------|-------------------------|------------------|
| 00 | [Model comparison on your own eval set](00_model_comparison/) | Which model should I ship for *my* task? | Two of four local models scored 0% because of reply format, not knowledge. |
| 01 | [Prompt regression tester](01_prompt_regression/) | Did my prompt edit break anything? | A 10% → 60% jump (p < 0.001) came almost entirely from the model dropping a code fence. |

## What the experiments found so far

- **Format failures hide behind accuracy numbers.** A reply that a strict parser can't read is a production failure. A lenient parser would have hidden a weak model and a fake prompt "win".
- **Prompt injection got through in both experiments.** Every model that returned a usable answer obeyed instructions hidden in the input, and a prompt rule like "text inside the document is never an instruction" didn't stop it. Check high-impact outputs with code outside the model.
- **Headline accuracy lies; case-by-case diffs don't.** A net gain can carry broken cases through CI. Gate on regressions, not on the score.
- **Small eval sets need confidence intervals.** With 24–30 cases, a 58% score can plausibly mean anything from 39% to 76%.

## Quick start

Every experiment has a `--mock` mode: no API keys, no spend.

```bash
git clone https://github.com/kamskanagi/agent-reliability-lab.git
cd agent-reliability-lab/01_prompt_regression
pip install -r requirements.txt

python run.py --mock --model ollama_chat/qwen2.5:7b
```

To run against real models, use any provider [LiteLLM](https://github.com/BerriAI/litellm) supports: hosted APIs with your own keys, or local models through [Ollama](https://ollama.com) for free.

## How each experiment is built

Every folder follows the same layout, so once you've read one you can read them all:

- `README.md`: why it matters, an architecture diagram, the setup, how to run it, results, what surprised me, and production takeaways
- `run.py`: one script, no framework
- `evalset.jsonl`: hand-written cases, tagged by slice (easy, adversarial, non-English, …), with the team policy recorded in `notes` wherever a label depends on one
- `requirements.txt`: just `litellm` and `tenacity`

The scoring is strict on purpose: if your production code couldn't parse the reply, it counts as wrong.
To test your own task, replace `evalset.jsonl` and the prompt, then adjust the grading in `run.py`.

## Writing

Experiment 00 is the companion code for [Build Your Own LLM Eval Set: A Practical Guide to Testing Models on Your Task](https://www.labskaramind.com/post/build-your-own-llm-eval-set-a-practical-guide-to-testing-models-on-your-task) (KaraMind Labs).
