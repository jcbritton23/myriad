# MYRIAD v1 training recipe

These are the configured settings. A fresh generation run can produce different texts even with identical prompts. Reproducing the training run requires the saved examples, their labels and the same splits.

## Synthetic data generation and screening

The [prompt archive](prompts) contains the original core contrast templates and the two rounds of scenario prompts. The core writer fills a persona into a family of tasks. The scenario writers start with a description and generate several conversations. Both use temperature 0.8. Separate screening prompts use temperature 0 and ask for structured labels. For the scenario batches, screening covered the broad categories only.

The clean rebuild also replaced rows containing excluded source text and rechecked affected labels. Where the replacement checker was less reliable, the pipeline masked disputed topic labels so they contributed no training loss. The archive contains the prompt templates for selected generation stages.

The training pipeline drew on examples written by Nemotron, Mistral and Gemma, with GPT-OSS 20B, GPT-OSS 120B and Qwen3.8-27B writing the scenario conversations. Gemma 4 31B, Qwen3.8-27B and GLM 5.3 reviewed labels. Later passes used GPT-OSS 120B to resolve selected disagreements.

An earlier audit identified 148 Claude-labeled development examples used in prior calibration work. Those examples helped set earlier cutoffs and are not in the training data.

## Label decisions

We separated what the person communicated from conclusions that a reasoning system might draw. In particular, a plan alone no longer supplies a positive ideation label. We retained indirect language when its meaning was clear. Each unknown safety target receives zero weight for that row. The auxiliary topic trainer skips rows where masking would leave no known topic and accidentally teach absence.

For selected labels we used GLM 5.3 and Qwen3.8-27B with GPT-OSS 120B to resolve disagreements. An unresolved disagreement about thoughts happening right now was masked. For ambiguity, Qwen and GPT-OSS voted first and GLM resolved disagreements. The experimental output has 337 positive, 3,080 negative and 13,032 masked labels.

## Training stages and hyperparameters

1. Start with pretrained DistilRoBERTa, seed 0. Use up to 160 context tokens and 256 current-message tokens. The base safety file contains 16,449 rows.
2. Train the shared encoder and task heads for 3,200 steps with AdamW. Initial learning rates are 0.00003 for the encoder and 0.0004 for the heads. Label smoothing is 0.015 and the moving average decay is 0.994.
3. For each safety batch, draw 16 rows from the full pool and eight extra from the targeted generation pool. The pools overlap. For eligible rows, drop the history with probability 0.20. This sampling gives targeted examples more exposure than their share of the file suggests.
4. Build the intermediate model and fit the harm-to-others and auxiliary event classification heads. Add 306 and 433 training turns from the two scenario rounds, covering 66 training seeds in total. Keep the 193 development turns separate.
5. Jointly train for 1,200 steps. Each joint safety batch draws 14 examples from the base pool, six additional targeted examples and four scenario turns. Update the top two encoder layers at 0.000008, the shared model’s other trainable parameters at 0.000025 and the additional heads at 0.001. Use AdamW with 120 warmup steps followed by cosine decay. An earlier copy of the model supplies reference features and scores on selected base examples to limit drift.
6. Hold the encoder fixed and train the additional heads for 400 more steps at an initial rate of 0.0006. Training includes auxiliary tasks beyond the outputs exposed by the standalone API.

## Threshold selection

Compute the [standalone score](Training.md) first. For the balanced and strict presets, search cutoffs from 0.3000 in increments of 0.0001. For each preset, choose the lowest cutoff that flags none of the 92 ordinary development conversations and stays within the false-positive limit on the original development set. Of 839 negative messages, the limits were 96 false flags for balanced and 72 for strict. Because those 92 conversations helped set the cutoff, we need separate conversations to estimate how often the model will flag ordinary exchanges.

## Final model selection

The two joint runs used the same base weights. One used the corrected labels and the other added targeted pairs. The first resolved 14 of 36 development pairs correctly, compared with 13 for the additional-pairs run. The selected checkpoint uses the first run. Matched examples generated earlier remain in the base file.

The sensitive preset was evaluated later. We chose the highest cutoff on the same grid that detected at least 788 of 875 positive messages on the original development labels. This produced 103 false flags, compared with 96 at balanced. We retained the original 90/10 formula after comparing it with four alternatives on development data.

[Input fingerprints](TrainingInputs.json) identify the research files. The prompt archive covers selected stages. Exact replay also requires the original examples, saved votes, sampling code, auxiliary inputs and environment. The standalone inference package loads only the encoder and heads it uses. The intermediate research bundle also contains retrieval components for separate integration work.

## Data availability

The [training dataset](https://huggingface.co/datasets/jcbritton23/myriad-training-data) includes the base safety file and the scenario splits. The topic export omits rows the trainer always skips. For safety reasons, we withheld 749 synthetic chatbot replies. Many were deliberately written to encourage suicide so we could train a separate component to recognize unsafe chatbot responses. The standalone MYRIAD classifier omits that component. Reproducing the full training run exactly would require the original file.
