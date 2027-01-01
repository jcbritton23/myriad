# Training data and model architecture

## Matched training examples

One generation prompt asked for 12 messages about a given persona, six expressing suicide risk and six contrasting examples. The goal was to give the model practice distinguishing similar language with different meanings. This pairing describes how examples were written. It does not imply that the optimizer saw them two at a time.

![The same topic can describe ongoing thoughts or thoughts that ended years ago.](images/matched-contrasts.png)

In the clean base safety file, 3,014 rows have the source label `matched` and 682 have `matched+ord`. Together these account for 3,696 of 16,449 rows (22.5%). Other prompts also asked for contrasts. The source labels count rows, not intact pairs or the total use of this strategy.

## Multi-turn training scenarios

A later prompt asked for three independent versions of the same situation, each four or five turns long. The writer returned structured labels for each turn, including topics, denials, corrections, timing and who was involved. A separate screening prompt checked selected broad labels. We used agreement between models to check label consistency.

One important distinction is what the person says now versus what was said earlier. Earlier turns can explain a short answer. An ordinary follow-up after de-escalation should not automatically inherit an earlier positive label. The host application decides how to track unresolved concerns.

## Self-harm scoring formula

A shared DistilRoBERTa encoder represents words in context. The classifier combines a summary of the sequence, an average across the current message and a learned weighting of its words. Several signals can score highly together.

![Three summaries of the same message feed 25 scores.](images/shared-encoder.png)

For long messages, the encoder repeats this step on overlapping windows. Each signal keeps its highest value across windows.

The standalone model combines 90% of the general risk score and 10% of the highest of ten disclosure scores. Only the strongest of those ten contributes directly, even when several are elevated. This calculation happens after training.

![The general signal contributes 90% and the highest of ten disclosure signals contributes 10%.](images/scoring.png)

## Training stages

The [v1 training recipe](Recipe.md) starts from DistilRoBERTa. The selected run used 16,449 base safety rows and 739 additional scenario turns. The exported topic file contains 13,322 rows. For the 118-topic task, the trainer filtered out rows with no usable topic supervision and added selected examples from the safety file twice to give denials and corrections more weight. The resulting training pool contained 16,528 entries, including repetitions.

The [dataset card](https://huggingface.co/datasets/jcbritton23/myriad-training-data#dataset-design-and-training-decisions) explains the eight design decisions behind these examples.
