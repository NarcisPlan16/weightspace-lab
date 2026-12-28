---
title: "Iterate with an LLM"
---

## Two modes

- **Round by round.** Once the patch is evaluated, the next request tells the LLM what it fixed and what it broke. Evaluated rounds are kept in a list and can be restored.
- **Automatic.** You set a main metric and, if you like, more conditions. The app proposes and evaluates on its own until all of them are met on validation. The best round is left as a draft: saving it is up to you.

In automatic mode you confirm the first request and the limits. The others can be inspected.

## Your own network

Any network that is [measured](/weightspace-lab/docs/measure-your-network/) can be iterated on, in both modes. Queries and trials need the network to run on this computer and data, so not a server evaluation. [Bring your own network](/weightspace-lab/docs/bring-your-own-network/) follows one from start to end.

## What the LLM is sent

This is what the default protocol sends for a measured network opened from a file. **Review the request** shows the exact text before it leaves your computer.

- **The network.** Name, task, description and names of the inputs, from the card (the first 100 inputs). Each layer with its sizes, activation and tensors, what is assumed, the notes about it and the data, and which tensors cannot be changed.
- **The measure.** Whether the built-in task, your `evaluation.py` or your server measures it, the description of the evaluation, the threshold, and each metric with its name, unit and whether higher or lower is better.
- **The weights**, or figures of them if the network is large.
- **Your goal**, and the criteria in automatic mode.
- **Validation figures** of the starting weights, how many examples are correct, and up to 12 examples, the worst first: number, input (only if it has 8 values or fewer), class or target, output, error and whether it is wrong. With 2 to 20 groups, figures of each group. An [`evaluation.py` with `describe`](/weightspace-lab/docs/measure-your-network/#what-the-llm-is-told-of-the-examples) writes this part of the examples itself.
- **The effect of a patch.** Each metric before and after, saying whether it improved or got worse, and by how much. It never says that the patch is good as a whole. Then the examples fixed and broken or, if examples are not marked right or wrong, those whose error went down and up the most.
- **Earlier rounds**, one line each (20 at most), the discarded weights and why the last reply was not valid.
- **Answers to queries and trials**, if you allow them.

A [protocol](/weightspace-lab/docs/protocols/) in Python also gets data: up to 200 examples with up to 64 values of each input and target.

### Large networks

With more than 30 layers, the structure is told by blocks, and blocks that are alike appear once, as `×60`. The outline has at most 60 lines, and the rest is asked for with `stats`.

### What is never sent

- The **test set**: no input, target, group or figure of it.
- With queries and trials, anything of the **confirmation half**, not even its figures.
- What your code or server **prints or says in its errors**. The LLM gets a fixed sentence.
- The **code** of `network.py` or `evaluation.py`, and the keys of your server.

Whatever you write yourself in the card, in the evaluation, in the names of metrics or in what `describe` returns is sent as it is. And code of yours that reads files on its own can put anything in it.

### Halves

With a test split and at least two validation examples or groups, validation is split in two halves. Examples are told only of the **exploration** half. Without queries and trials, the figures, the history and the criteria are of all validation, so the confirmation half is counted in them, but none of its examples is told. With queries and trials, the confirmation half is kept completely apart.

## Without a measure

With a network that is not measured, nothing is measured. The LLM can still propose changes round by round: they are checked and can be saved, but **nobody has measured their effect**, and the next request cannot say what they fixed or broke. There is no automatic iteration and no trials, so the parts of this page about criteria, stop controls and queries do not apply.

## Protocols

What the LLM receives and how its reply is read is decided by a [protocol](/weightspace-lab/docs/protocols/), chosen under **Protocol**. The one called **Default** sends the weights as integers and reads statements. You can make your own, for example to get whole matrices back. This page describes the default one where they differ.

## Query and try

With **Can query and try**, the LLM does not have to propose blindly. During a round it can read pieces of the weights and their figures, find the most influential neurons (only if the evaluation has a loss; otherwise the neurons with the largest incoming weights), look at activations of exploration examples and try changes before proposing. You set the most queries (20) and trials (5) of each round. The box is ticked by default when the weights of the model take more than 50,000 tokens. A protocol can require it or not use it.

- **Two halves.** The LLM only sees one half of the validation examples, also in the history. The other half, confirmation, decides the criteria and the best round. The interface shows both figures. With 100 examples in each half, the margin of error is still considerable: a difference of a few points may be chance.
- **Large networks.** With the default protocol, or a template that uses `{{weights}}`, if the weights take more tokens than the threshold under **Reply options**, they are not all sent: the LLM gets the structure, figures for each matrix and the 20 most influential neurons, and asks for what it needs.
- **What you authorise.** You see the first request and the budget, and that authorises the whole round: the answers to its queries are sent without asking again. They appear as they happen, **Stop** ends the iteration keeping the best confirmed round, and every step is saved with the proposal.
- **Cost.** Each step is one more request that carries the conversation so far. With Claude, prompt caching makes the repeated part cheaper, and the estimate counts it at its price.

The test set is still measured only on saving, and never leaves your computer.

## No repeats

The history the LLM receives says which changes were tried in each round. A proposal is invalid, and is not evaluated, if it changes no weight or if the weights it gives were already tried, even if written another way. The comparison uses 4 decimals and counts the changes made by hand.

In automatic mode, a repeated proposal counts as invalid. With the default values, two in a row stop the iteration.

It only compares with the rounds the backend holds in memory: if you restart it, earlier ones do not count.

## Criteria

Any metric of the evaluation can be a condition. One where higher is better takes a minimum, and one where lower is better, such as a loss or false alarms, a maximum. The broken examples, compared with the starting version, are one too when examples are marked right or wrong. The best round is the one meeting most conditions; on a tie, the main metric decides.

A version that is not measured yet is measured first, before anything is asked of the LLM.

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
- Max changes per proposal, when the reply is read as statements: 64 by default, up to 256 with the default protocol. One statement can change a whole matrix. Each protocol sets its own maximum.
- With the default protocol, the weights are sent as whole numbers with one scale per matrix, with an error below 0.5 % of the largest value in each.
- A request is rejected if its estimate, on the high side, does not fit the model's context. Claude's API reports it; for other providers you enter it, 200,000 tokens by default. Large networks cost a lot: a model with 132,609 weights is a few hundred thousand tokens per request.
- With a high effort, raise the wait per reply too.

## Space on disk

When an LLM proposes whole matrices, they wait in `data/drafts` until you save them in a version. **Settings**, the gear at the top, decides what happens to them:

- **Keep them on disk**, the default: they are still there if the app stops.
- **Only in memory**: they take no disk space, but are lost when the app stops. The text of each request and reply is still written to `data/proposals`.
- **Limit**: 2 GB by default. Above it, those not used for longest are deleted. An empty field is no limit. It also applies in memory.
- **Free up space**: deletes now everything that can be deleted, after asking you.

Neither the limit nor that button deletes the matrices of saved versions, those in your current drafts, or the best and last ones of the latest iteration of each model. Those that have just been proposed or evaluated are also kept for two minutes. For this reason they can take more than the limit. The drafts of a browser that has not opened the model for 30 days are no longer protected, and neither are those of a tab that has been open but asleep for more than a day, if another tab has replaced them.

A round whose matrices were deleted stays in the list with its results, but it can no longer be restored: ask for the proposal again.

The log in `data/proposals` has no limit unless you set one. Above it, the oldest entries are deleted.

### Delete by hand

**Settings › Manage what is stored** lists the log, the saved versions and the unsaved matrices, with what each one takes. Delete one, several or all those of a model.

- **Log**: saved versions keep their own copy of the proposals they come from. Unsaved rounds lose that record.
- **Versions**: they are lost with their evaluation. Export them first if you may need them. The original cannot be deleted.
- **Unsaved matrices**: the rounds that used them cannot be restored.

What a current draft or an iteration in progress uses is locked. Discard the draft to free it.

Each version keeps every change since the original, so you can delete the one it comes from. It still says which one it was, marked as deleted. The inherited changes stay in it, and so do the matrices it needs: deleting a version may free less than it takes. The number of a deleted version is not used again.

## Cost

It is an estimate from the tokens the API reports and the prices in the form. With Claude, the app trims the maximum reply so that a round does not exceed what is left. With other providers it can only check between rounds, so the last one may go over. An interrupted request may be billed without appearing in the cost shown. For a firm cap, also set a spending limit on your provider account.

The iteration lives in the backend's memory: it goes on if you close the page, but not if you stop the backend.
