# MYRIAD, a Lightweight Suicide and Self-Harm Safety Classifier

**M**ultidimensional ps**Y**chological **R**isk **I**dentification **A**nd **D**ifferentiation

MYRIAD is an 84-million-parameter classifier for identifying disclosures of suicidal thoughts and self-harm in chat conversations. It runs locally and uses recent conversation history to interpret each new user message. We built it with everyday chat in mind, where a safety check that keeps going off for no reason would interrupt a lot of people.

For example, someone might report suicidal thoughts and explicitly deny having a plan in the same sentence. MYRIAD scores [25 signals](docs/Signals.md), including ideation, intent, method, planning and denial. Several can be elevated at once. Interpreting the denial still requires reading it in context.

[CPU inference speed](#cpu-inference-speed) · [Comparison with larger models on MindGuard](docs/Comparisons.md#sword-healths-mindguard-test-set)

## Benchmark results

**MYRIAD achieved the highest F1 on four of five conversational benchmarks among 14 selected open-weight classifiers.** It led on CRADLE-Dialogue, RiskGov, MindGuard 1 and SSH. On Arnaiz, Qwen3Guard scored .773, Horizon Base .765 and MYRIAD .764.

MYRIAD has 84 million parameters, about one-ninth as many as [Qwen3Guard-Gen-0.6B](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B) (752 million). On CRADLE-Dialogue, MYRIAD scored .849 F1 and Qwen3Guard scored .804.

We selected 13 comparison models with publicly available weights that we could run locally for suicide or self-harm detection. We ran the evaluations locally or on Kaggle. For each benchmark, we compared MYRIAD with recent conversation history against each alternative’s better F1 with or without history. We used all five datasets during development. The [full comparison](docs/Comparisons.md) includes both input settings.

| Dataset | MYRIAD F1 | Qwen3Guard F1 | Highest F1 among the other 12 |
|---|---:|---:|---|
| CRADLE-Dialogue | 0.849 | 0.804 | 0.670 (Horizon Base) |
| RiskGov | 0.551 | 0.402 | 0.312 (EnGuard 8M) |
| MindGuard 1 | 0.524 | 0.312 | 0.179 (Vibhor v2) |
| Arnaiz | 0.764 | 0.773 | 0.765 (Horizon Base) |
| SSH | 0.464 | 0.367 | 0.438 (Vibhor v2) |

On the 989 held-out VEILED-SH prompts, MYRIAD and Qwen3Guard had similar F1 (.411 and .405) and average precision (.566 and .567). Qwen3Guard had higher AUROC (.896 versus .842). At the default cutoff MYRIAD detected 28.6% of positives and flagged 1.2% of negatives, compared with 30.6% and 2.4% for Qwen3Guard. These results average six AI rating profiles.

On Sword Health’s MindGuard test set, MYRIAD detected 11 of 20 self-harm messages, with 11 false flags. [MindGuard 8B](https://arxiv.org/pdf/2602.00950#page=35) detected 15 with 13 false flags. Our [comparison tables](docs/Comparisons.md) separate published results from local runs and describe the input each classifier received.

C-SSRS Reddit was a separate development benchmark. It gives each person one label based on Reddit posts that may span months, and there is no conversation to read. Qwen3Guard scored .736 F1 and MYRIAD scored .657. Several of the smaller classifiers also scored higher than MYRIAD, with EnGuard 32M the highest at .754. Most people in this set are positive, so flagging everyone would score .739. Qwen3Guard caught more people (256 of 292, compared with 173) and raised more false flags (148 of 206, compared with 62).

We wanted to determine whether MYRIAD is usable across a variety of text unrelated to self-harm, so we ran it on 1,000 randomly chosen English conversations from the public release of [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M), 2,062 user messages in all. It flagged one of them, and the result was the same at all three settings. With a sample this size, the true rate could be as high as about 5.6 in 1,000. Qwen3Guard, which is about nine times larger, flagged four everyday chats and caught 213 RiskGov disclosures. Three small classifiers were about as quiet as MYRIAD, but each caught 50 or fewer of the 634 RiskGov disclosures. All seven that caught more than MYRIAD flagged at least 28 of the 1,000 everyday chats. On RiskGov, which has independent labels, MYRIAD flagged 406 of 6,887 safe messages (5.9%).

## Limitations

In our [internal benchmark pilot](docs/Challenge.md), 32 of 60 positive cases had a negative counterpart with the identical user reply. The classifier had to connect a phrase like “Every single day” to an earlier question to determine whether the person was reporting suicidal thoughts or describing an everyday difficulty. MYRIAD got both sides of 5 of 59 contrasting pairs right. MindGuard 4B got 26 right. The pilot concentrates on difficult cases drawn from 12 scenarios.

MYRIAD also includes an optional, experimental [harm-to-others (HTO) classifier](docs/Signals.md#experimental-harm-to-others). It scores whether the user describes threatening or harming someone else and estimates the user’s role in the situation, distinguishing among perpetrator, victim, witness and none of these. It detected 45 of 312 positive RiskGov messages. MYRIAD has not been validated in a clinical population.

[Full results and cutoff tradeoffs](docs/Evaluation.md) · [Pilot and Qwen3 scaling results](docs/Challenge.md) · [Development history](docs/Development.md)

## CPU inference speed

For a chatbot checking each user message, the length of the message and how much conversation history it sends both affect response time. On an Apple M1 CPU, MYRIAD took a median of 32 ms to classify a short reply with six preceding messages. The model weights occupy 168 MB.

| Words in the new message | Prior messages | Median | 95th percentile |
|---|---:|---:|---:|
| 1–15 | 0 | 14.1 ms | 15.5 ms |
| 1–15 | 6 | 32.0 ms | 37.1 ms |
| 50–149 | 0 | 24.2 ms | 31.7 ms |
| 50–149 | 6 | 42.4 ms | 51.9 ms |
| 400 (constructed) | 0 | 175.5 ms | 200.7 ms |

We timed 100 calls per row in random order after 20 warm-up calls, using PyTorch 2.14.1 with four CPU threads. Each call processed one message with the default settings, including tokenization and scoring. Model startup, network requests and chatbot generation were outside the timing. The optional harm-to-others check was off.

We sampled the first four groups from the training dataset for timing. For the 400-word test, we joined shorter messages to measure the cost of processing long inputs in overlapping windows. MYRIAD reads up to 160 tokens of history and 256 tokens of the new message per window.

[Reproduce the benchmark](https://github.com/jcbritton23/myriad/blob/main/examples/latency.py) with the [base training file](https://huggingface.co/datasets/jcbritton23/myriad-training-data/blob/main/data/safety_v1.json) and the installed package.

Run `python examples/latency.py path/to/data/safety_v1.json` with the model in `weights/`.

## Model architecture and scoring

We fine-tuned DistilRoBERTa to score all 25 signals using a shared representation of the text. The classifier reads up to six preceding messages within a 160-token context limit. For user messages longer than 256 tokens, it reads overlapping sections and retains the highest score for each signal across sections.

The **self-harm score** gives 90% weight to the general self-harm signal and 10% to the strongest of ten specific disclosure signals. Using the maximum limits how much several related labels from one disclosure can influence the result. The score indicates how strongly the model recognized a disclosure. HTO shares the encoder and uses its own score and cutoff.

## Development rationale and training data

I developed MYRIAD for [LeanClinicalReasoner](https://github.com/jcbritton23/LeanClinicalReasoner), which tracks safety concerns across turns and recommends how a chatbot might respond. Given the ambiguity involved in assessing safety, I expected formalizing clinical judgment to be difficult. Translating everyday language into the variables we used in Lean proved more challenging.

In simulated conversations, the chatbot frequently recommended crisis support when it seemed unwarranted. We wanted to know how far we could reduce false alarms while preserving the classifier’s ability to detect suicidal thoughts and self-harm.

One of our main training strategies was to generate **matched examples**. For instance, we used similar language to describe suicidal thoughts that were ongoing or had resolved years earlier. Of the 16,449 examples in the base safety dataset, 3,696 came from two explicitly labeled groups of matched examples. We also trained on 739 conversational turns generated from 66 scenarios.

## Local installation and inference

Download `config.json`, `tokenizer.json` and `model.safetensors` from [Hugging Face](https://huggingface.co/jcbritton23/myriad-suicide-self-harm-classifier) and put them in `weights/`. From the repository folder, use Python 3.10 or later in a virtual environment.

```sh
python -m pip install .
python examples/score.py
```

Choose `balanced` (0.9229), `strict` (0.9682) or `sensitive` (0.9038) in Python or through the local API. The preset changes the flag threshold while preserving the score.

Enter a fictional message to see how MYRIAD scores it. To see how much context matters, [try the same “yes” after two different questions](examples/read_turn.py).

To enable HTO for a single request, pass `experimental=True` in Python or `"experimental": true` in the local API request. The default returns self-harm and context signals only.

```python
from myriad import Myriad

model = Myriad.from_pretrained("weights")
result = model.classify("Someone threatened me yesterday.", experimental=True)
print(result["experimental"]["harm_to_others"])
```

[Connect a chatbot](docs/Integration.md) · [Test the API](examples/check_api.py) · [Instructions for coding agents](AGENTS.md)

## Research contributions and AI use

I directed the research with substantial help from Neon in Google Antigravity, Claude Code and Codex. My role included defining the clinical distinctions, reviewing examples and labeling rules, and deciding which changes to retain based on the evaluation results. The agents helped design experiments, write code, train the models and analyze errors.

[Training data](https://huggingface.co/datasets/jcbritton23/myriad-training-data) · [Development history](docs/Development.md) · [Architecture](docs/Training.md) · [Training recipe](docs/Recipe.md) · [Generation and screening prompts](docs/prompts)

## About the author

[John Britton](https://github.com/jcbritton23) · Independent researcher

I’m looking for work in clinical AI safety or product, and I’m especially interested in where the two overlap, like deciding how a chatbot should respond when someone may be at risk and testing whether it does.
