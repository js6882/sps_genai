# Assignment 5

## Post-train GPT-2 to follow a reply format

The starting policy is the GPT-2 checkpoint from the Module 9 activity, fine-tuned on Nectar. The target reply is a single sentence of the form `The answer is <answer>.` Each prompt gives a fact, a question about that fact, and a fixed worked example of the format.

### RL setup

| Component | Implementation |
|---|---|
| State | The prompt and all tokens generated so far |
| Action | Sample one token from the GPT-2 policy |
| Episode | One reply, with a 24-token cap and standard transcript turn boundaries |
| Terminal reward | 0 if the reply omits the expected answer term. Otherwise 3 for mentioning the term, 1 for the prefix, 1 for ending the line with a period, and 2 for matching the complete format. |
| Policy update | Sample six replies to the same prompt. Subtract their mean reward and divide by their population standard deviation. Weight each reply's token log probabilities by its resulting advantage. Skip groups with identical rewards. |
| Trainable weights | LoRA adapters on GPT-2 attention and projection layers |
| Reference policy | The frozen Module 9 checkpoint. A KL penalty of 0.05 anchors token probabilities to that policy. |

This is a group-baselined REINFORCE update. The training script samples its own replies and updates the adapter using terminal rewards. The fixed format example is part of the prompt. The script writes neither the prefix nor the final period into generated replies. Both policies use the same stop markers to identify the end of an assistant turn.

The initial experiment awarded format points even when the answer was missing and learned to generate superficial formatting cues. The submitted run gates formatting rewards on mentioning the reference answer and provides a fact in each prompt so that the reward measures answer formatting on grounded questions.

### Held-out results

The training run used 48 rollout groups across 16 prompts. The optimizer updated the policy on 39 groups. For evaluation, each policy generated four replies for each of eight held-out questions. Both used the same prompts, random seed, temperature, and token budget.

| Metric | Module 9 checkpoint | After RL |
|---|---:|---:|
| Exact format | 13/32 (40.6%) | 32/32 (100%) |
| Expected answer term present | 23/32 (71.9%) | 26/32 (81.3%) |
| Both checks passed | 10/32 (31.3%) | 26/32 (81.3%) |
| Mean terminal reward (0–7) | 3.78 | 5.69 |

For “Which planet is best known for its rings?”, one baseline reply was “The answer is Jupiter.” The RL model replied “The answer is Saturn.” on all four samples. All 32 RL replies followed the format, but six omitted the reference term. Term matching is a proxy for factual correctness because an answer can mention the expected word in a misleading statement. These results describe the small, grounded evaluation set.

[Full evaluation and training history](results/evaluation.json)

### Reproduce

Run these commands from the `assignment5` directory. Put the Module 9 GPT-2 checkpoint at `../Module 9/text-generation-api/models/gpt2-nectar` or pass `--base /path/to/gpt2-nectar` when running `train_rl.py`. The included adapter needs those base weights.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python train_rl.py --output reproduced-results
.venv/bin/python train_rl.py --evaluate-adapter results/adapter
```

To generate a reply for a new fact and question:

```sh
.venv/bin/python train_rl.py --evaluate-adapter results/adapter --eval-samples 1 \
  --context 'The Amazon River flows through Brazil.' \
  --question 'Which country does the Amazon River flow through?'
```

The saved adapter reproduced the held-out results when reloaded. In the separate
example above it returned “The answer is Scandinavia.” The reply followed the
format and gave the wrong answer, which illustrates the limits of this run.
