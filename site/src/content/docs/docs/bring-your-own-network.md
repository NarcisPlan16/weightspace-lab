---
title: "Bring your own network"
---

This guide follows one example from start to end: a small autoencoder that watches eight sensors of a machine. You open it, check that it is computed well, see how it does, change a weight, ask an LLM for changes, save and export. [At the end](#with-your-own-network), the same with your network.

Everything in the example is synthetic. The figures below come from measuring it with no real LLM. What an LLM proposes changes from one time to the next, so none of its replies is shown.

## Make the example

With the app [installed](/weightspace-lab/docs/installation/), run this from the root of the project, with the same Python:

```bash
python backend/scripts/make_autoencoder.py
```

It writes a model in `data/models/sensor-autoencoder` and an evaluation in `data/evaluations/sensor-autoencoder`. It overwrites nothing: if they are already there, it stops. With `--out FOLDER` it writes into another data folder.

The autoencoder takes the eight readings and learns to give back normal ones. A large error says that something is wrong: above a threshold, the sample raises an alarm. Validation and test have 24 runs of 40 samples each, 16 runs normal and 8 with a faulty sensor.

## Open it

Start the app, or reload the page, and choose **sensor-autoencoder** under **Model**. The **Structure** tab shows four linear layers: `encoder.0`, `encoder.2`, `decoder.0` and `decoder.2`.

The **Original** is not measured when you open it. In the evaluation panel, press **Measure**.

## Check the known figure

The card says that the reconstruction error of the original weights on validation is 0.0164787. After measuring, the panel says whether the app gets the same. It does here, so the network is computed as whoever made it expected. A [known figure](/weightspace-lab/docs/measure-your-network/#a-known-figure) does not prove that everything is right.

## Look at the evaluation

| Metric | Validation | Test |
|---|---|---|
| Reconstruction error (squared) | 0.0165 | 0.0219 |
| Detected faults (FDR), higher is better | 82.5 % | 99.4 % |
| False alarms (FAR), lower is better | 0.9 % | 2.8 % |

Validation and test differ because their runs and their faults are different. The panel also draws the error of each sample against the threshold, and how the errors are spread.

## Edit a weight and measure

1. In **Structure**, open the layer `encoder.0`, and go to the **Matrix** tab.
2. Under **Biases**, double-click the first value, about 0.5042. Write `0.4042` and press Enter.
3. Press **Evaluate 1 change**.

On validation, FDR goes from 82.5 % to 87.8 % and FAR stays at 0.9 %, with 18 samples fixed and 1 broken. The reconstruction error gets worse, from 0.0165 to 0.0178. All of it is shown: you decide what matters.

To keep it, write a name and press **Save the version**. The test is measured then. It says something that validation did not: FDR stays at 99.4 %, and FAR goes up from 2.8 % to 3.3 %.

## Ask an LLM for a round

You need a [provider](/weightspace-lab/docs/installation/): Claude, Ollama or a server compatible with the OpenAI API.

1. Choose **Original** in the list of versions and open the **Proposal** tab.
2. With **Round by round**, write a goal, such as *Detect more faults without raising false alarms*.
3. Press **Review the request** (with a local model, **Ask for a patch**). Read what will leave your computer, and send it.
4. Press **Evaluate** to measure the proposal.

The request says what the network is, how it is measured, what each metric means, the weights, the figures on validation and some samples, the worst first. No test data goes in it. See [what is sent](/weightspace-lab/docs/iterate-with-llm/#what-the-llm-is-sent). If you ask for another round, the LLM also gets what the patch fixed and broke.

## Start an automatic iteration

1. Press **Discard** to drop the patch, and stay on **Original**.
2. In **Proposal**, choose **Automatic**.
3. Set the main metric to **Detected faults (FDR)**. Next to it you see what the version gives now, and the target starts a little better: write 90. Then **Add a condition**: **False alarms (FAR)** with 3.
4. Leave the 10 rounds, or set your own limits, and confirm the first request.

It stops when both are met on validation, or at the first limit. The best round is left as a draft.

These criteria can be met. For example, subtracting 0.1 from the sixth bias of `encoder.0` (from 0.0733 to −0.0267) gives an FDR of 91.3 % and a FAR of 2.3 % on validation. Whether your LLM finds that or another way, the evaluation says.

Leave **Can query and try** unticked to have the criteria decided on all of validation, as above. If you tick it, the LLM sees only one half of validation and the other half [decides](/weightspace-lab/docs/iterate-with-llm/#query-and-try). The halves differ quite a lot here: the original detects 89.4 % of the faults on one and 75.6 % on the other.

## Save and export

Write a name and press **Save the version**. Read its test figures before trusting it: meeting a criterion on validation does not mean meeting it on test. With the change of the example above, test FDR is 100 %, but FAR is 4.7 %, above the 3 % asked for.

Then press **Export**, followed by the name of the version. You get a `.zip` with `model.toml`, `weights.pt` and the evaluation. The data goes in only if you tick **Include the data of the evaluation**. To use the weights, see [Export and use in PyTorch](/weightspace-lab/docs/open-your-network/#export-and-use-in-pytorch).

## With your own network

The steps are the same. What changes is what you give the app:

| What | Choose |
|---|---|
| The weights | A [file of weights](/weightspace-lab/docs/open-your-network/#what-you-can-open), imported or copied into `data/models`. |
| How it is computed | The [card](/weightspace-lab/docs/open-your-network/#the-card), if its layers run one after another. Otherwise a [`network.py`](/weightspace-lab/docs/open-your-network/#networkpy). Not needed with a server. |
| What measures it | A [data file](/weightspace-lab/docs/measure-your-network/#the-data-file) with a built-in task, an [`evaluation.py`](/weightspace-lab/docs/measure-your-network/#evaluationpy) or a [server](/weightspace-lab/docs/measure-your-network/#a-server-the-endpoint). |

Before you iterate:

- Write a [figure you know](/weightspace-lab/docs/measure-your-network/#a-known-figure) in the card and check that it matches.
- Give the data a test split, and groups if samples are related. See [Halves, groups and warnings](/weightspace-lab/docs/measure-your-network/#halves-groups-and-warnings).
- Read [what the LLM is sent](/weightspace-lab/docs/iterate-with-llm/#what-the-llm-is-sent): names, descriptions and validation examples of yours are in it.
- With a server, the LLM cannot query or try, and gets no inputs of examples.
