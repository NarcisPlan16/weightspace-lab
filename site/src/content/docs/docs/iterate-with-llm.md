---
title: "Iterate with an LLM"
---

## Two modes

- **Round by round.** Once the patch is evaluated, the next request tells the LLM what it fixed and what it broke. Evaluated rounds are kept in a list and can be restored.
- **Automatic.** You set a main metric and, if you like, more conditions. The app proposes and evaluates on its own until all of them are met on validation. The best round is left as a draft: saving it is up to you.

In automatic mode you confirm the first request and the limits. The others can be inspected.

## No repeats

The history the LLM receives says which changes were tried in each round. A proposal is invalid, and is not evaluated, if it changes no weight or if the weights it gives were already tried, even if written another way. The comparison uses 4 decimals and counts the changes made by hand.

In automatic mode, a repeated proposal counts as invalid. With the default values, two in a row stop the iteration.

It only compares with the rounds the backend holds in memory: if you restart it, earlier ones do not count.

## Criteria

Accuracy, correct predictions of each class, loss (cross-entropy) and a maximum of points broken compared with the starting version. The best round is the one meeting most conditions; on a tie, the main metric decides.

## When it stops

An empty field means no limit. Rounds, time and cost are always visible; the other controls are under **More stop controls**.

| Control | Default |
|---|---|
| Rounds | 10 |
| Total time | no limit |
| Cost | no limit |
| Rounds in a row without improvement | no limit |
| Invalid proposals in a row | 2 |
| API errors in a row | 1 |
| Wait per reply | 5 min |

At least rounds, time or cost must be set. If you tolerate more than one API error, it retries with a pause that grows up to one minute. A rejected key or request always stops it.

## Request size

Tokens, maximum changes and the model's context are under **Reply options**.

- Max tokens per reply: with Claude, 64,000 by default, or the model's maximum if lower. Reasoning uses them too.
- Max changes per proposal: 64 statements by default, up to 256. One statement can change a whole matrix.
- The weights are sent as whole numbers with one scale per matrix, with an error below 0.5 % of the largest value in each.
- A request is rejected if its estimate, on the high side, does not fit the model's context. Claude's API reports it; for other providers you enter it, 200,000 tokens by default. Large networks cost a lot: a model with 132,609 weights is a few hundred thousand tokens per request.
- With a high effort, raise the wait per reply too.

## Cost

It is an estimate from the tokens the API reports and the prices in the form. With Claude, the app trims the maximum reply so that a round does not exceed what is left. With other providers it can only check between rounds, so the last one may go over. An interrupted request may be billed without appearing in the cost shown. For a firm cap, also set a spending limit on your provider account.

The iteration lives in the backend's memory: it goes on if you close the page, but not if you stop the backend.
