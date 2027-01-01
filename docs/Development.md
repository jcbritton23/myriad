# MYRIAD development history

I originally started working on the classifier as part of [LeanClinicalReasoner](https://github.com/jcbritton23/LeanClinicalReasoner). Given the ambiguity involved in managing safety and risk, I expected the clinical reasoning to be difficult to formalize. I think translating what someone was saying into the variables we were using in Lean ended up being the more challenging part.

## Over-escalation

We were already doing fairly well in a couple of areas when we looked at how often the chatbot was recommending crisis support in conversations where it seemed unnecessary. I later came across [Sword Health’s work on MindGuard](https://sword.com/newsroom/introducing-mindguard) and saw that they were also looking at false alarms and how those might contribute to over-escalation.

A lot of the subsequent work involved making small changes, usually one at a time, and benchmarking along the way to see how much we could bring down false alarms while still picking up on disclosures of suicidal thoughts and self-harm.

## MiniLM retrieval and inference time

An earlier version used MiniLM to find similar messages in a bank of examples. In a CPU profile of that version, running MiniLM took a median of 52 ms per turn. Searching the bank took about 1.2 ms. Most of the time went into encoding several pieces of text.

We retrained the part that reviewed candidate disclosures so it could work without MiniLM. On one internal development set, the comparison looked like this.

| Earlier experiment | Suicidal ideation recall | False positive rate |
|---|---:|---:|
| Retrained with the full set of inputs | 96.0% | 15.0% |
| Retrained without MiniLM | 92.6% | 11.4% |

Removing MiniLM cost us some detections and reduced false alarms. On a separate single-message development set, the version without MiniLM reached 0.882 F1 versus 0.835 for the frozen earlier system. That second comparison also changed the training. These early experiments helped us choose a simpler architecture for MYRIAD.

## Contrast pairs and conversation history

We asked writers to vary the meaning while keeping the situation familiar. Someone might describe wanting a difficult week to end or wanting their life to end. We also varied when a disclosure appeared in a conversation. The first message might describe distress, the third might introduce suicidal thoughts, and a later one might return to an everyday topic.

The hard part is deciding what the latest message adds. Earlier context can explain a brief answer. A previous disclosure can also cause a classifier to keep flagging ordinary replies. The latest classification and the question of whether a safety concern remains unresolved serve different purposes. Lean tracks the second over time.

## Combined self-harm score

One encoder now supplies several signals. We kept the general self-harm score and gave the strongest of ten more specific signals a smaller role. When several labels apply to one disclosure, only the highest of those ten contributes directly. The [training recipe](Recipe.md) explains how we chose the operating cutoffs.

## Training data and reproducibility

As the capabilities of frontier models become increasingly available in open-weight models, I would hope that advances in safety follow a similar trajectory. I think transparency is particularly important in safety research because many of these are empirical questions that others could help investigate given access to the training data, methods and model weights.

This project was made possible by existing open-weight models and publicly available benchmarks, and I wanted to contribute in a similar way.
