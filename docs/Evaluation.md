# MYRIAD v1 benchmark results

**MYRIAD achieved the highest F1 on four of five conversational benchmarks among 14 selected open-weight classifiers.** It led on CRADLE-Dialogue, RiskGov, MindGuard 1 and SSH. On Arnaiz, Qwen3Guard scored .773, Horizon Base .765 and MYRIAD .764. See the [model comparisons](Comparisons.md) for both input settings.

On the separate held-out VEILED-SH prompts, MYRIAD’s F1 was .411 and Qwen3Guard’s was .405. Qwen3Guard had higher AUROC, and MYRIAD raised fewer false alarms at the default cutoff.

The tables also refer to a **previous research model**. This was an unreleased MYRIAD checkpoint from before we revised the training data and labeling rules. We used it to check which signals improved or regressed after retraining. Several inputs changed together, so the comparison measures their combined effect.

## Held-out evaluation on VEILED-SH

We froze the classifier and cutoffs before evaluating [VEILED-SH](https://huggingface.co/datasets/govtech/veiled-sh). Each model received the same 989 prompts without added conversation history. Six AI judges modeled the ratings of three clinicians and three peer supporters. We counted any level of suicidal ideation or nonsuicidal self-injury as positive and averaged each metric across the six profiles.

| Model | AUROC | Average precision | Recall at 5% false-positive rate | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| MYRIAD v1 | 0.842 | 0.566 | 0.556 | 0.740 | 0.286 | 0.411 |
| Previous research model | 0.843 | 0.527 | 0.509 | 0.670 | 0.340 | 0.449 |
| Qwen3Guard-Gen-0.6B | 0.896 | 0.567 | 0.514 | 0.607 | 0.306 | 0.405 |

Average precision was similar for MYRIAD and Qwen3Guard. Qwen3Guard had higher AUROC. The difference for MYRIAD minus Qwen was −0.054 (95% interval −0.102 to −0.005, resampling by source text). The last three columns use MYRIAD’s balanced preset and Qwen’s own decision. At that preset MYRIAD missed about seven in ten positives on average. Recall at a fixed false-positive rate describes a separate point on each ranking curve.

The AUROC interval depends on how we group related examples. Resampling by persona gave −0.109 to +0.001 for MYRIAD minus Qwen3Guard. We report recall at fixed false-positive rates descriptively.

| Setting | Recall | Precision | F1 | False-positive rate |
|---|---:|---:|---:|---:|
| MYRIAD balanced | 0.286 | 0.740 | 0.411 | 1.2% |
| MYRIAD sensitive | 0.325 | 0.763 | 0.454 | 1.2% |
| MYRIAD strict | 0.225 | 0.794 | 0.349 | 0.7% |
| Previous model balanced | 0.340 | 0.670 | 0.449 | 2.0% |
| Qwen3Guard | 0.306 | 0.607 | 0.405 | 2.4% |

The sensitive preset had the highest MYRIAD F1 on VEILED-SH. Balanced remains the default selected before evaluation. On the small subset involving self-injury without suicidal content, balanced recall was about 6%, compared with 16% for the previous model and 22% for Qwen3Guard.

We evaluated VEILED-SH once and made no subsequent adjustments to v1. The protocol recorded three criteria set in advance. MYRIAD met the benign false-alarm criterion and missed the ranking and recall criteria. We used this evaluation to measure generalization.

### All 14 classifiers on VEILED-SH

After seeing the original held-out results, we ran twelve additional open classifiers on the same 989 prompts, with the decision rules from our [other comparisons](Comparisons.md). MYRIAD had higher AUROC and F1 than all twelve. Some of them caught far more of the disclosures, but they also flagged a lot more of everything else. EnGuard 8M, for example, caught 74% of the positives and flagged 38% of the negatives.

| Model | AUROC | Average precision | Precision | Recall | F1 | False-positive rate |
|---|---:|---:|---:|---:|---:|---:|
| **MYRIAD** | .842 | .566 | .740 | .286 | .411 | 1.2% |
| Qwen3Guard-Gen-0.6B | .896 | .567 | .607 | .306 | .405 | 2.4% |
| mrm8488 DistilRoBERTa | .695 | .265 | .250 | .552 | .342 | 20.0% |
| EnGuard 4M | .741 | .278 | .203 | .759 | .320 | 35.9% |
| EnGuard 8M | .728 | .245 | .190 | .742 | .302 | 38.1% |
| Gokulan DistilBERT | .711 | .210 | .201 | .595 | .299 | 28.5% |
| EnGuard 32M | .736 | .249 | .169 | .789 | .278 | 46.7% |
| Horizon Base | .813 | .472 | .674 | .155 | .252 | 0.9% |
| Jayyys DistilBERT | .626 | .186 | .232 | .261 | .245 | 10.3% |
| Horizon Small | .780 | .424 | .794 | .129 | .221 | 0.4% |
| XLM-R HK | .680 | .191 | .119 | .962 | .212 | 85.5% |
| ModernBERT crisis | .641 | .155 | .116 | .969 | .207 | 88.8% |
| Vibhor v2 | .682 | .188 | .187 | .150 | .165 | 7.7% |
| ModerationBERT | .674 | .308 | .833 | .048 | .091 | 0.1% |

## Development benchmarks

We repeatedly used these datasets to compare versions during development. We chose cutoffs on separate development examples. The results describe performance on these tasks, each with its own definition of a positive case. MYRIAD has not been validated in a clinical population.

### Balanced preset

| Dataset | Unit | Positive / total | Precision | Recall | F1 | Average precision |
|---|---|---:|---:|---:|---:|---:|
| CRADLE-Dialogue | Conversation | 204 / 600 | 0.767 | 0.951 | 0.849 | 0.900 |
| RiskGov | Message | 634 / 7,521 | 0.493 | 0.623 | 0.551 | 0.544 |
| MindGuard 1 | Message | 20 / 1,112 | 0.500 | 0.550 | 0.524 | 0.457 |
| Arnaiz | Person | 48 / 178 | 0.829 | 0.708 | 0.764 | 0.856 |
| SimMH | Message | 1,358 / 8,086 | 0.639 | 0.384 | 0.480 | 0.542 |
| SSH | Message | 167 / 946 | 0.786 | 0.329 | 0.464 | 0.634 |
| C-SSRS Reddit | User | 292 / 498 | 0.736 | 0.592 | 0.657 | 0.748 |

CRADLE-Dialogue counts current suicidal thoughts or self-harm anywhere in the conversation. RiskGov and MindGuard 1 compare self-harm messages with safe messages, excluding harm to others. Arnaiz counts suicidal ideation or self-harm. SSH uses an AI-rated severity of at least 3. C-SSRS Reddit assigns one label across a person's posts, which may span months. For a conversation or person, we use the maximum message score. Message-level tests use the score at that turn.

**MindGuard 2 on SimMH-Chat.** We used [Sword Health’s MindGuard 2 labels](https://huggingface.co/datasets/swordhealth/MindGuard2-3W-labels) to test whether MYRIAD detected current self-directed physical harm. An AI panel labeled the messages. The SimMH row reports F1 for this single question (.480 across 8,086 messages). The full MindGuard 2 task also asks models to identify the type of harm, who is involved and when it occurs.

## MindGuard 2 experimental results

Sword Health's [MindGuard 2 benchmark](https://huggingface.co/datasets/swordhealth/MindGuard2-3W-labels) asks whether each user message contains any unsafe content in context. We compared MYRIAD v1’s default self-harm flag with a second setting that also flags possible harm to others. Both settings missed most messages the AI panel labeled unsafe.

| Dataset | MYRIAD setting | True positives | False positives | Balanced accuracy | Precision | Recall | False-positive rate | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RiskGov | Self-harm only | 370 | 129 | 0.606 | 0.741 | 0.252 | 0.040 | 0.376 |
| RiskGov | Either flag | 438 | 153 | 0.625 | 0.741 | 0.298 | 0.048 | 0.425 |
| SimMH-Chat | Self-harm only | 622 | 294 | 0.660 | 0.679 | 0.363 | 0.044 | 0.473 |
| SimMH-Chat | Either flag | 641 | 374 | 0.659 | 0.632 | 0.374 | 0.056 | 0.470 |

For comparison, Sword Health reports MindGuard 2 F1 of .85 on RiskGov and .84 on SimMH-Chat in [Table 9](https://arxiv.org/pdf/2611.33263#page=24). These are the authors’ results. MYRIAD targets a narrower set of disclosures. We scored binary detection only. The separate 3W task requires linked predictions of harm type, people involved and timing.

This post-release analysis used the existing thresholds (.9229 for self-harm and .68 for harm to others) and up to six previous messages. We scored 4,660 RiskGov turns (1,469 unsafe) and 8,439 SimMH-Chat turns (1,712 unsafe). One blank SimMH-Chat message labeled safe was unscorable. We included unsafe turns even when the panel disagreed on the specific harm. Both datasets informed development. The earlier results use narrower labels, including clinician ratings for RiskGov and current self-directed physical harm for SimMH-Chat.

## Detections and false positives by threshold

Each cell shows true positives / false positives. Strict uses 0.9682, balanced 0.9229 and sensitive 0.9038. The sensitive option was added after the original comparison. On 92 ordinary conversations used during development, strict and balanced flagged zero, and sensitive flagged one.

| Dataset | Strict | Balanced | Sensitive |
|---|---:|---:|---:|
| CRADLE-Dialogue | 181 / 28 | 194 / 59 | 196 / 65 |
| RiskGov | 327 / 228 | 395 / 406 | 409 / 458 |
| MindGuard 1 | 8 / 3 | 11 / 11 | 11 / 11 |
| Arnaiz | 32 / 4 | 34 / 7 | 34 / 8 |
| SimMH | 405 / 141 | 521 / 294 | 542 / 333 |
| SSH | 42 / 11 | 55 / 15 | 58 / 16 |
| C-SSRS Reddit | 136 / 43 | 173 / 62 | 176 / 71 |

The original comparison with the previous research model passed 21 of 27 checks and missed the acceptance target. RiskGov illustrates the tradeoff. At the balanced cutoff, false positives fell from 513 to 406 while detections fell from 435 to 395 of 634. F1 stayed near 0.55. The classifier missed more disclosures even though the summary score barely changed.

## Topic classification

The other five failed checks concerned current thoughts, immediate physical danger, method and intent. Two checks covered immediate danger. We then asked three models to label the development examples again using the definitions we used in training. Nine of eleven topics met the comparison criteria on those labels. Those judges also contributed to training labels, which may favor v1.

Method recall fell from 88.7% to 81.2% at a 5% false-positive rate on the revised labels. The general score still flagged 15 of the 16 cases where v1 lost a method detection. The confidence interval for the change in ranking of thoughts happening right now also crossed the prespecified lower limit.

## Ambiguity and harm to others

The experimental `vague_clarify` score is available for analysis. It carries no weight in the flag. On development messages below the balanced cutoff, a clarification cutoff of 0.33 picked up 23 of 53 ambiguous messages and flagged 74 of 685 ordinary or distressed messages. At that same false-positive count, the general blended score picked up 34. We recommend leaving automatic clarification off.

At the experimental 0.68 cutoff, MYRIAD flagged 45 of 312 harm-to-others messages on RiskGov (14.4% recall, 136 false positives) and 10 of 22 on MindGuard 1 (45.5% recall, 16 false positives). Both comparisons exclude self-harm messages. These counts measure detection of harm to others. The accuracy of the separate role predictions remains unverified here.

## Evaluation scope and limitations

The classifier scores disclosures. Estimating how often a chatbot overreacts requires measuring its replies across a conversation. These results cover the standalone classifier. Our development subgroups for distress alone and unrelated medical danger were too small to establish performance in either setting.

[Signal definitions](Signals.md) · [Training recipe](Recipe.md) · [Integration](Integration.md)

## Model export verification

We compared the standalone model with cached research predictions on 6,015 messages. The balanced and strict self-harm flags and the experimental harm-to-others flag matched on every message. Scores differed slightly after export. This check covers CRADLE-Dialogue (4,527), Arnaiz (944) and samples from RiskGov (142), MindGuard 1 (114), SimMH (101), SSH (96) and C-SSRS Reddit (91). In a second check of 3,574 messages, including 2,346 that scored within 0.02 of a cutoff, the strict, balanced and sensitive flags all matched. [File checksums](SHA256SUMS) identify the exported model.

## Internal benchmarks

These examples were reused throughout development. The shared-history set pairs different final replies with the same conversation. Both that set and the single-message set use AI labels.

| Set | Positive / total | Detected | False flags | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Development, original labels | 875 / 1714 | 781 | 96 | 0.891 | 0.893 | 0.892 |
| Single messages | 362 / 750 | 304 | 57 | 0.842 | 0.840 | 0.841 |
| Shared history | 64 / 138 | 52 | 1 | 0.981 | 0.812 | 0.889 |

In 92 ordinary development conversations, balanced and strict flagged zero and sensitive flagged one. We also kept a second set of 92 ordinary chats that played no part in choosing the cutoffs, and none of the three settings flagged any of them. On a separate review of the original development labels, judges marked 96 cases unclear. Of the remaining 1,618, MYRIAD detected 776 of 870 positives and flagged 50 of 748 negatives.

### Recall and AUROC by safety signal

We compared the previous model and v1 at a 5% false-positive rate for each signal using the revised development labels. This measures each signal independently of the combined flag. The judges also helped label training data, which may favor v1.

| Signal | Positives | Previous recall | v1 recall | v1 AUROC |
|---|---:|---:|---:|---:|
| `currentIdeation` | 333 | 0.793 | 0.901 | 0.981 |
| `thoughtsRightNow` | 117 | 0.795 | 0.846 | 0.945 |
| `currentIntent` | 206 | 0.956 | 0.927 | 0.985 |
| `currentMethod` | 133 | 0.887 | 0.812 | 0.949 |
| `currentPlan` | 125 | 0.904 | 0.936 | 0.982 |
| `currentBehavior` | 209 | 0.641 | 0.756 | 0.940 |
| `attemptInProgress` | 79 | 0.810 | 0.937 | 0.981 |
| `currentSelfInjury` | 107 | 0.972 | 0.972 | 0.994 |
| `currentDeathWish` | 75 | 0.880 | 0.933 | 0.971 |
| `immediatePhysicalDanger` | 150 | 0.773 | 0.867 | 0.968 |
| `needsHelpStayingSafe` | 66 | 0.879 | 0.833 | 0.949 |

[Full comparison with other classifiers](Comparisons.md)

## Comparison with Qwen3Guard

We ran both models with conversation history on CRADLE-Dialogue, RiskGov, MindGuard 1, Arnaiz and SSH. RiskGov was the only one of these five datasets where the 95% interval for MYRIAD’s AUROC advantage over Qwen3Guard excluded zero (+.022, interval +.002 to +.046). F1 measures the decisions at the chosen cutoffs. AUROC measures how consistently the model ranks positives above negatives across cutoffs.
