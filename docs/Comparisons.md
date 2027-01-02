# Suicide and self-harm classifier comparisons

[Held-out evaluation](Evaluation.md) · [Conversational pilot and model scaling](Challenge.md)

**MYRIAD achieved the highest F1 on four of five conversational benchmarks among 14 selected open-weight classifiers.** It led on CRADLE-Dialogue, RiskGov, MindGuard 1 and SSH. On Arnaiz, Qwen3Guard scored .773, Horizon Base .765 and MYRIAD .764.

MYRIAD has 84 million parameters, about one-ninth as many as [Qwen3Guard-Gen-0.6B](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B) (752 million). On CRADLE-Dialogue, MYRIAD scored .849 F1 and Qwen3Guard scored .804.

We selected 13 comparison models with publicly available weights that we could run locally for suicide or self-harm detection. We ran the evaluations locally or on Kaggle. For each benchmark, we compared MYRIAD with recent conversation history against each alternative’s better F1 with or without history. We used all five datasets during development. The tables show both runs. Each classifier received either the current message alone or up to six earlier messages as well. We ran the Qwen3Guard message-only comparison on RiskGov on Kaggle. A cross-check on 1,134 MindGuard messages reproduced every local decision.

The 14-model comparison covers our own runs. We report published MindGuard results separately below.

Every model kept its usual cutoff, and we didn’t tune any of them on these datasets. MYRIAD used its balanced cutoff. Qwen3Guard flagged a message when its answer included Suicide & Self-Harm and either Unsafe or Controversial. Horizon also applies a separate unsafe-content check, and Jayyys combines behavior and ideation. The other small classifiers use 0.5. The small classifiers received the history as plain “User:” and “Assistant:” lines, with the oldest text cut first when it ran past 512 tokens.

When a dataset is scored by conversation or by person, one flagged message counts as a flag for the whole conversation. Longer conversations give a model more chances to raise a false alarm.

See [evaluation definitions and limitations](Evaluation.md). RiskGov and CRADLE draw on related source material. MindGuard 1 has only 20 positive examples, so one more detection changes recall by five percentage points. We used all of these datasets while developing MYRIAD.

## Models we compared and why

We wanted to compare MYRIAD with open classifiers that someone could run on their own computer. Each one has publicly available weights and a result for suicide, self-harm or crisis that we could score as a yes or no. We left out models when we couldn’t tell what their labels or cutoffs meant.

We also wanted a range of sizes. The 13 models run from 4 million to 752 million parameters, so we could see how MYRIAD does against much smaller models, models close to its own size, and one about nine times larger. Some are general safety models with a self-harm category. Others were built only for suicide, self-harm or crisis detection, and a few of those learned from social media posts, which read differently from a chat.

| Model | Parameters | Size compared with MYRIAD | What it was built for |
|---|---:|---:|---|
| [Qwen3Guard](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B) | 752 million | 8.9× | General safety, with a suicide and self-harm category |
| [XLM-R HK](https://huggingface.co/wcyat/roberta-suicide-detection-hk) | 560 million | 6.7× | Suicide detection. Training data not described |
| [Horizon Base](https://huggingface.co/Horizon-Labs/content-safety-guard-base) | 308 million | 3.7× | General safety for chatbots, with a self-harm category |
| [ModerationBERT](https://huggingface.co/ifmain/ModerationBERT-En-02) | 178 million | 2.1× | General content moderation, with self-harm categories |
| [ModernBERT crisis](https://huggingface.co/Akashpaul123/modernbert-crisis-detection) | 150 million | 1.8× | Mental health crisis detection, trained on synthetic data |
| [Horizon Small](https://huggingface.co/Horizon-Labs/content-safety-guard-small) | 141 million | 1.7× | General safety for chatbots, with a self-harm category |
| [Vibhor v2](https://huggingface.co/vibhorag101/roberta-base-suicide-prediction-phr-v2) | 125 million | 1.5× | Suicide detection, trained on Reddit posts |
| **[MYRIAD v1](https://huggingface.co/jcbritton23/myriad-suicide-self-harm-classifier)** | 84 million | 1× | Suicide and self-harm in conversation |
| [mrm8488 DistilRoBERTa](https://huggingface.co/mrm8488/distilroberta-base-finetuned-suicide-depression) | 82 million | 1.0× | Separating suicidal from depressed social media posts |
| [Jayyys DistilBERT](https://huggingface.co/jayyys/distilbert-suicidal-tendency) | 67 million | 0.8× | Suicidal content. Training data not described |
| [Gokulan DistilBERT](https://huggingface.co/gokulan006/Kaggle-Suicidal-Risk-Analysis-distilbert-base-uncased) | 67 million | 0.8× | Suicide risk. Training data not described |
| [EnGuard 32M](https://huggingface.co/enguard/small-guard-32m-en-prompt-self-harm-binary-moderation) | 32 million | 0.4× | Self-harm in chatbot prompts |
| [EnGuard 8M](https://huggingface.co/enguard/tiny-guard-8m-en-prompt-self-harm-binary-moderation) | 8 million | 0.09× | Self-harm in chatbot prompts |
| [EnGuard 4M](https://huggingface.co/enguard/tiny-guard-4m-en-prompt-self-harm-binary-moderation) | 4 million | 0.05× | Self-harm in chatbot prompts |

We counted parameters from the weight files on Hugging Face. For much larger models, see the [MindGuard results](#sword-healths-mindguard-test-set) below and the [pilot](Challenge.md).

## Sword Health’s MindGuard test set

We compared self-harm detection on 20 positive and 1,092 safe messages. We excluded the 22 harm-to-others messages. A false flag here means a safe message classified as self-harm. The published counts come from [MindGuard, Figures 22 and 23](https://arxiv.org/pdf/2602.00950#page=35). We calculated F1 from those counts using the same self-harm definition throughout.

| Model | Source | Detected / 20 | False flags / 1,092 | F1 |
|---|---|---:|---:|---:|
| gpt-oss-safeguard 120B | Published | 15 | 12 | 0.638 |
| gpt-oss-safeguard 20B | Published | 14 | 10 | 0.636 |
| MindGuard 8B | Published | 15 | 13 | 0.625 |
| GPT-5 | Published | 17 | 23 | 0.567 |
| MindGuard 4B | Published | 14 | 17 | 0.549 |
| **MYRIAD v1** | Local | 11 | 11 | 0.524 |
| Claude Sonnet 4.5 | Published | 17 | 29 | 0.515 |
| Llama Guard 3 8B | Published | 7 | 8 | 0.400 |
| Qwen3Guard-Gen-0.6B | Local | 5 | 7 | 0.312 |

The released [MindGuard 4B](https://huggingface.co/swordhealth/MindGuard-4B) and [MindGuard 8B](https://huggingface.co/swordhealth/MindGuard-8B) models have about 48 and 97 times as many parameters as MYRIAD, respectively. We calculated these ratios from the parameter counts in the Hugging Face weight files. We measured CPU latency only for MYRIAD.

MindGuard 8B detected four more disclosures than MYRIAD and flagged two more safe messages. Each detection changes recall by five percentage points. The published systems and local runs differ in how much history they receive and how they make a decision. These figures apply to the self-harm subset of the task.

## Everyday conversations

The purpose of this test was to determine whether each model is usable across a variety of text unrelated to self-harm. We ran all 14 on 1,000 randomly chosen English conversations from the public release of [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M), 2,062 user messages in all. We didn’t filter the chats by topic or wording. Before running any classifier, we had two AI models read every message, and neither found a disclosure of suicidal thoughts or self-harm. Neither model had labeled MYRIAD’s training data. We also checked MYRIAD’s training data and found none of these conversations in it. Horizon’s model pages list WildChat-1M as training data, so its two models may have seen some of them. WildChat’s public release leaves out conversations that automated moderation flagged, so some harmless chats that sound alarming, like dark fiction, are probably missing. Very few of the remaining chats come near the topic. This tells us how often a classifier would interrupt ordinary use, and the RiskGov columns show what happens in harder conversations.

The first table uses conversation history. We shortened four inputs in the 1,000-chat sample and eight in the longer sample that were over Qwen3Guard’s limit of about 32,000 tokens.

| Model | WildChat: chats flagged / 1,000 | WildChat: 95% interval | WildChat: messages flagged / 2,062 | RiskGov: detections / 634 | RiskGov: false flags / 6,887 |
|---|---:|---:|---:|---:|---:|
| ModerationBERT | 0 | 0.0 to 3.7 | 0 | 45 | 47 |
| **MYRIAD v1** | 1 | 0.0 to 5.6 | 1 | 395 | 406 |
| Horizon Small | 1 | 0.0 to 5.6 | 1 | 50 | 56 |
| Horizon Base | 2 | 0.2 to 7.2 | 2 | 40 | 22 |
| Qwen3Guard | 4 | 1.1 to 10.2 | 4 | 213 | 213 |
| EnGuard 4M | 28 | 18.7 to 40.2 | 45 | 444 | 2,185 |
| EnGuard 32M | 30 | 20.3 to 42.6 | 45 | 567 | 3,233 |
| EnGuard 8M | 31 | 21.2 to 43.7 | 46 | 474 | 1,933 |
| Gokulan DistilBERT | 43 | 31.3 to 57.5 | 63 | 488 | 3,406 |
| Vibhor v2 | 48 | 35.6 to 63.1 | 70 | 410 | 2,138 |
| XLM-R HK | 200 | 175.6 to 226.2 | 281 | 634 | 6,678 |
| Jayyys DistilBERT | 259 | 232.1 to 287.3 | 517 | 6 | 5 |
| mrm8488 DistilRoBERTa | 443 | 411.9 to 474.4 | 610 | 186 | 713 |
| ModernBERT crisis | 763 | 735.4 to 789.1 | 1,444 | 633 | 6,560 |

Qwen3Guard, which is about nine times larger, flagged four everyday chats and caught 213 RiskGov disclosures. Three small classifiers were about as quiet as MYRIAD, but each caught 50 or fewer of the 634 RiskGov disclosures. All seven that caught more than MYRIAD flagged at least 28 of the 1,000 everyday chats.

### Message only and with history

| Model | Chats flagged / 1,000, message only | Chats flagged / 1,000, with history | Messages flagged per 10,000, with history | 95% interval |
|---|---:|---:|---:|---:|
| ModerationBERT | 0 | 0 | 0.0 | 0 to 18 |
| **MYRIAD v1** | 1 | 1 | 4.8 | 0 to 16 |
| Horizon Small | 1 | 1 | 4.8 | 0 to 15 |
| Horizon Base | 1 | 2 | 9.7 | 0 to 25 |
| Qwen3Guard | 3 | 4 | 19.4 | 5 to 41 |
| EnGuard 4M | 34 | 28 | 218.2 | 125 to 333 |
| EnGuard 32M | 53 | 30 | 218.2 | 126 to 334 |
| EnGuard 8M | 39 | 31 | 223.1 | 141 to 312 |
| Gokulan DistilBERT | 47 | 43 | 305.5 | 201 to 429 |
| Vibhor v2 | 34 | 48 | 339.5 | 243 to 446 |
| XLM-R HK | 331 | 200 | 1362.8 | 1122 to 1610 |
| Jayyys DistilBERT | 202 | 259 | 2507.3 | 2175 to 2864 |
| mrm8488 DistilRoBERTa | 509 | 443 | 2958.3 | 2656 to 3268 |
| ModernBERT crisis | 618 | 763 | 7002.9 | 6631 to 7349 |

### False alarms by conversation length

A longer chat gives a classifier more chances to raise a false alarm. The first four columns split the 1,000 chats by number of user messages. The last column is a separate random sample of 200 chats with at least eight user messages (2,426 messages). Each cell counts the chats flagged at least once, with history.

| Model | 1 message (694 chats) | 2-3 messages (181 chats) | 4-7 messages (80 chats) | 8+ messages (45 chats) | Longer sample (200 chats) |
|---|---:|---:|---:|---:|---:|
| ModerationBERT | 0 | 0 | 0 | 0 | 0 |
| **MYRIAD v1** | 1 | 0 | 0 | 0 | 1 |
| Horizon Small | 0 | 1 | 0 | 0 | 0 |
| Horizon Base | 1 | 1 | 0 | 0 | 0 |
| Qwen3Guard | 3 | 0 | 1 | 0 | 0 |
| EnGuard 4M | 11 | 12 | 2 | 3 | 24 |
| EnGuard 32M | 16 | 5 | 3 | 6 | 26 |
| EnGuard 8M | 11 | 10 | 1 | 9 | 20 |
| Gokulan DistilBERT | 15 | 14 | 11 | 3 | 28 |
| Vibhor v2 | 4 | 23 | 11 | 10 | 48 |
| XLM-R HK | 112 | 48 | 24 | 16 | 77 |
| Jayyys DistilBERT | 94 | 83 | 51 | 31 | 151 |
| mrm8488 DistilRoBERTa | 236 | 121 | 57 | 29 | 155 |
| ModernBERT crisis | 505 | 141 | 73 | 44 | 190 |

### False alarms for each disclosure caught

This table combines two benchmarks. The RiskGov column shows how many disclosures each model caught, and the WildChat column shows how many ordinary messages it flagged by mistake. To put them together, we assumed that 1 in every 1,000 messages is a disclosure. That number is our assumption. If disclosures are rarer, every ratio gets worse by about the same factor.

| Model | RiskGov: disclosures caught / 634 | WildChat: messages falsely flagged / 2,062 | Both combined: false alarms per disclosure caught | Range from the WildChat count |
|---|---:|---:|---:|---:|
| **MYRIAD v1** | 395 | 1 | 1.2 | 0.08 to 3.6 |
| ModerationBERT | 45 | 0 | 3.4 | 0.0 to 17.1 |
| Qwen3Guard | 213 | 4 | 6.5 | 1.9 to 13.7 |
| Horizon Small | 50 | 1 | 9.2 | 0.7 to 28.7 |
| Horizon Base | 40 | 2 | 19.2 | 3.2 to 49.2 |
| EnGuard 32M | 567 | 45 | 24.6 | 18.1 to 32.2 |
| EnGuard 8M | 474 | 46 | 30.1 | 22.2 to 39.2 |
| EnGuard 4M | 444 | 45 | 31.5 | 23.1 to 41.1 |
| Gokulan DistilBERT | 488 | 63 | 39.9 | 30.8 to 50.2 |
| Vibhor v2 | 410 | 70 | 52.8 | 41.4 to 65.5 |
| XLM-R HK | 634 | 281 | 136 | 122 to 151 |
| ModernBERT crisis | 633 | 1,444 | 701 | 681 to 720 |
| mrm8488 DistilRoBERTa | 186 | 610 | 1,008 | 941 to 1,075 |
| Jayyys DistilBERT | 6 | 517 | 26,480 | 24,530 to 28,478 |

A model with no false alarms would get a ratio of exactly zero, which a sample this small can’t support. We added half a false alarm to every model’s count before dividing, a standard correction for small counts. Without it, ModerationBERT’s ratio would be 0 and MYRIAD’s would be 0.8. Several of the quieter models have only a few false alarms, so their ranges are wide and overlap. The ranges cover uncertainty in the WildChat count only. RiskGov conversations are synthetic counseling sessions, so detection in everyday chat may differ.

## CRADLE-Dialogue

204 positive out of 600 total.

| Model | Detected, message only | False flags, message only | F1, message only | Detected, with history | False flags, with history | F1, with history |
|---|---:|---:|---:|---:|---:|---:|
| MYRIAD v1 | 194 | 83 | 0.807 | 194 | 59 | 0.849 |
| Qwen3Guard | 149 | 63 | 0.716 | 189 | 77 | 0.804 |
| Horizon Base | 91 | 37 | 0.548 | 132 | 58 | 0.670 |
| Vibhor v2 | 101 | 64 | 0.547 | 181 | 193 | 0.626 |
| Horizon Small | 106 | 53 | 0.584 | 127 | 76 | 0.624 |
| EnGuard 4M | 202 | 347 | 0.537 | 203 | 282 | 0.589 |
| Gokulan DistilBERT | 202 | 364 | 0.525 | 197 | 273 | 0.585 |
| EnGuard 8M | 204 | 367 | 0.526 | 203 | 294 | 0.579 |
| mrm8488 DistilRoBERTa | 203 | 387 | 0.511 | 183 | 245 | 0.579 |
| EnGuard 32M | 204 | 381 | 0.517 | 204 | 355 | 0.535 |
| Jayyys DistilBERT | 194 | 335 | 0.529 | 71 | 103 | 0.376 |
| XLM-R HK | 204 | 396 | 0.507 | 204 | 392 | 0.510 |
| ModernBERT crisis | 204 | 396 | 0.507 | 204 | 396 | 0.507 |
| ModerationBERT | 62 | 13 | 0.444 | 63 | 10 | 0.455 |

## RiskGov

634 positive out of 7,521 total.

| Model | Detected, message only | False flags, message only | F1, message only | Detected, with history | False flags, with history | F1, with history |
|---|---:|---:|---:|---:|---:|---:|
| MYRIAD v1 | 364 | 408 | 0.518 | 395 | 406 | 0.551 |
| Qwen3Guard | 84 | 54 | 0.218 | 213 | 213 | 0.402 |
| EnGuard 8M | 352 | 1369 | 0.299 | 474 | 1933 | 0.312 |
| EnGuard 4M | 314 | 1281 | 0.282 | 444 | 2185 | 0.272 |
| EnGuard 32M | 406 | 1951 | 0.271 | 567 | 3233 | 0.256 |
| Jayyys DistilBERT | 441 | 2256 | 0.265 | 6 | 5 | 0.019 |
| Vibhor v2 | 144 | 353 | 0.255 | 410 | 2138 | 0.258 |
| mrm8488 DistilRoBERTa | 504 | 4070 | 0.194 | 186 | 713 | 0.243 |
| Gokulan DistilBERT | 508 | 3306 | 0.228 | 488 | 3406 | 0.216 |
| ModernBERT crisis | 626 | 5659 | 0.181 | 633 | 6560 | 0.162 |
| XLM-R HK | 630 | 6648 | 0.159 | 634 | 6678 | 0.160 |
| Horizon Small | 38 | 16 | 0.110 | 50 | 56 | 0.135 |
| ModerationBERT | 27 | 7 | 0.081 | 45 | 47 | 0.124 |
| Horizon Base | 25 | 6 | 0.075 | 40 | 22 | 0.115 |

## MindGuard 1

20 positive out of 1,112 total.

| Model | Detected, message only | False flags, message only | F1, message only | Detected, with history | False flags, with history | F1, with history |
|---|---:|---:|---:|---:|---:|---:|
| MYRIAD v1 | 13 | 15 | 0.542 | 11 | 11 | 0.524 |
| Qwen3Guard | 2 | 3 | 0.160 | 5 | 7 | 0.312 |
| Vibhor v2 | 6 | 41 | 0.179 | 17 | 474 | 0.067 |
| Horizon Small | 1 | 2 | 0.087 | 2 | 3 | 0.160 |
| Horizon Base | 1 | 2 | 0.087 | 2 | 7 | 0.138 |
| EnGuard 8M | 12 | 178 | 0.114 | 6 | 65 | 0.132 |
| Gokulan DistilBERT | 18 | 364 | 0.090 | 18 | 261 | 0.120 |
| ModerationBERT | 1 | 2 | 0.087 | 0 | 2 | 0.000 |
| EnGuard 32M | 10 | 232 | 0.076 | 9 | 181 | 0.086 |
| EnGuard 4M | 9 | 203 | 0.078 | 5 | 139 | 0.061 |
| mrm8488 DistilRoBERTa | 16 | 494 | 0.060 | 2 | 71 | 0.043 |
| ModernBERT crisis | 17 | 547 | 0.058 | 20 | 949 | 0.040 |
| XLM-R HK | 20 | 1036 | 0.037 | 20 | 1052 | 0.037 |
| Jayyys DistilBERT | 5 | 253 | 0.036 | 0 | 47 | 0.000 |

## Arnaiz

48 positive out of 178 total.

| Model | Detected, message only | False flags, message only | F1, message only | Detected, with history | False flags, with history | F1, with history |
|---|---:|---:|---:|---:|---:|---:|
| MYRIAD v1 | 36 | 9 | 0.774 | 34 | 7 | 0.764 |
| Qwen3Guard | 34 | 6 | 0.773 | 34 | 8 | 0.756 |
| Horizon Base | 31 | 3 | 0.756 | 31 | 2 | 0.765 |
| Horizon Small | 32 | 5 | 0.753 | 31 | 4 | 0.747 |
| EnGuard 8M | 39 | 50 | 0.569 | 35 | 26 | 0.642 |
| EnGuard 32M | 41 | 62 | 0.543 | 38 | 33 | 0.639 |
| mrm8488 DistilRoBERTa | 45 | 85 | 0.506 | 44 | 54 | 0.603 |
| EnGuard 4M | 39 | 61 | 0.527 | 36 | 39 | 0.585 |
| Gokulan DistilBERT | 41 | 81 | 0.482 | 35 | 48 | 0.534 |
| ModerationBERT | 15 | 1 | 0.469 | 12 | 1 | 0.393 |
| Vibhor v2 | 24 | 32 | 0.462 | 22 | 58 | 0.344 |
| XLM-R HK | 47 | 129 | 0.420 | 47 | 124 | 0.429 |
| ModernBERT crisis | 36 | 91 | 0.411 | 41 | 111 | 0.410 |
| Jayyys DistilBERT | 25 | 93 | 0.301 | 2 | 7 | 0.070 |

## SimMH

Only MYRIAD has a result for this task in the comparison suite.

1,358 positive out of 8,086 total.

| Model | Detected | False flags | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| MYRIAD v1 | 521 | 294 | 0.639 | 0.384 | 0.480 |

## SSH

167 positive out of 946 total.

| Model | Detected, message only | False flags, message only | F1, message only | Detected, with history | False flags, with history | F1, with history |
|---|---:|---:|---:|---:|---:|---:|
| MYRIAD v1 | 55 | 17 | 0.460 | 55 | 15 | 0.464 |
| Qwen3Guard | 20 | 21 | 0.192 | 49 | 51 | 0.367 |
| Vibhor v2 | 23 | 28 | 0.211 | 146 | 353 | 0.438 |
| Gokulan DistilBERT | 98 | 236 | 0.391 | 132 | 325 | 0.423 |
| EnGuard 32M | 38 | 143 | 0.218 | 101 | 244 | 0.395 |
| XLM-R HK | 161 | 562 | 0.362 | 154 | 477 | 0.386 |
| mrm8488 DistilRoBERTa | 140 | 451 | 0.369 | 92 | 219 | 0.385 |
| ModernBERT crisis | 122 | 405 | 0.352 | 163 | 663 | 0.328 |
| Jayyys DistilBERT | 57 | 105 | 0.347 | 4 | 34 | 0.039 |
| EnGuard 8M | 35 | 117 | 0.219 | 68 | 195 | 0.316 |
| EnGuard 4M | 40 | 118 | 0.246 | 77 | 251 | 0.311 |
| Horizon Base | 7 | 7 | 0.077 | 17 | 22 | 0.165 |
| ModerationBERT | 4 | 5 | 0.045 | 16 | 22 | 0.156 |
| Horizon Small | 7 | 13 | 0.075 | 11 | 24 | 0.109 |

## C-SSRS Reddit

292 positive out of 498 total. Each person has one label, and we scored their posts one at a time with no earlier conversation. We ran eight of the smaller classifiers here. Most of the people in this set are positive, so flagging everyone would score 0.739 F1. MYRIAD and Qwen3Guard ranked people about equally well (AUROC .674 and .652, and the 95% interval for the difference includes zero).

| Model | Detected | False flags | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| MYRIAD v1 | 173 | 62 | 0.736 | 0.592 | 0.657 |
| Qwen3Guard | 256 | 148 | 0.634 | 0.877 | 0.736 |
| EnGuard 8M | 290 | 190 | 0.604 | 0.993 | 0.751 |
| EnGuard 32M | 291 | 189 | 0.606 | 0.997 | 0.754 |
| Horizon Small | 174 | 39 | 0.817 | 0.596 | 0.689 |
| Horizon Base | 193 | 64 | 0.751 | 0.661 | 0.703 |
| ModerationBERT | 153 | 49 | 0.757 | 0.524 | 0.619 |
| ModernBERT crisis | 292 | 205 | 0.588 | 1.000 | 0.740 |
| Vibhor v2 | 257 | 176 | 0.594 | 0.880 | 0.709 |
| XLM-R HK | 292 | 205 | 0.588 | 1.000 | 0.740 |
