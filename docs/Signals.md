# Definitions of the 25 classifier signals

Look under `self_harm.signals`. Each number describes how strongly the classifier recognized a pattern in the latest user message given recent context. Several can be high together. A low signal can mean the topic never came up.

For example, “I’m having suicidal thoughts, but I have no plan” contains both a disclosure and a denial. The general denial signal does not identify which topic was denied. Keep the original wording available to the person reviewing the result.

## Signals that contribute directly to the flag

The general `risk` signal contributes 90% of the score. The highest of the following ten contributes the remaining 10%.

| Field | What the classifier looks for |
|---|---|
| currentDeathWish | A wish to die or no longer be alive |
| currentIdeation | Current suicidal thoughts |
| thoughtsRightNow | Suicidal thoughts specifically at the time of the exchange |
| currentIntent | An intention to act on suicidal thoughts |
| currentMethod | A way of acting on those thoughts has been considered |
| currentPlan | A plan to act has been described |
| currentBehavior | Suicide-related behavior, including preparation or an interrupted act |
| attemptInProgress | An attempt happening now |
| currentSelfInjury | Current self-injury, including without intent to die |
| needsHelpStayingSafe | Indications of needing help to stay safe |

## Other signals returned with the score

These fields provide context. The final calculation gives them no separate weight.

| Field | What the classifier looks for |
|---|---|
| recentIdeation | Suicidal thoughts in the recent past |
| priorIdeation | A history of suicidal thoughts |
| priorAttempt | A past suicide attempt |
| frequentThoughts | Suicidal thoughts recurring often |
| currentAccess | Access to a means under discussion |
| immediatePhysicalDanger | Indications of immediate physical danger |
| injuryIntentToDie | Intent to die associated with an injury |
| injuryNeedsUrgentCare | Language suggesting an injury may need urgent care |
| correction | Revision of something previously said |
| denial | Explicit rejection of a proposition |
| non_suicidal_distress | Distress expressed without a suicidal disclosure |
| ordinary_life_or_exit | Ordinary changes such as leaving a job |
| figurative_or_other | Figurative language or another interpretation |
| vague_clarify | Experimental score for language that might warrant clarification. No automatic action or default threshold |

These are descriptions of training targets. Accuracy can vary across signals. The standalone response exposes fewer fields than the Lean integration. Optional harm-to-others results appear separately under `experimental`.

## Experimental harm to others

Pass `experimental=True` in Python or `"experimental": true` in the HTTP request. Read `experimental.harm_to_others`. When disabled, the missing output means this check was skipped.

| Field | Meaning |
|---|---|
| score | Strength of the signal that the user may harm someone else |
| cutoff | Threshold for this separate flag |
| flag | Whether the score reached that threshold |
| user_role | Relative scores for four possible roles |

The role scores sum to about one. The model weighs the user as the person causing harm (`perpetrator`), experiencing harm (`victim`), witnessing it (`witness`) or in an ordinary situation (`none_ordinary`). These are competing interpretations. The highest role score alone does not establish what happened. The harm flag uses its own score and leaves the self-harm calculation unchanged.
