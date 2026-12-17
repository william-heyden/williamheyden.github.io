---
title: "Weight-Space Programming on CLIP: Building a Harness for an LLM That Edits Weights Without Gradients"
date: 2026-12-16
draft: false
tags: ["Weight-Space Programming", "LLM Agents", "Zero-Shot Learning", "CLIP", "Computer Vision"]
summary: "A preview of a draft manuscript. A reasoning LLM runs in a sandboxed Python kernel with autograd turned off and edits CLIP's weights directly. The post covers the harness design, the linear algebra of what a weight edit can do to a bilinear classifier, and how to evaluate an editing agent against references that involve no agent."
---

Almost every weight in a modern network was put there by an optimizer. *Weight-space programming* (WSP) asks what happens if you take the optimizer out and put a general-purpose reasoning model in its place. The model reads the weights, works out what a part of the network computes, and writes new values, guided only by a specification in natural language. Zero-shot classification is my field, and in zero-shot classification the class name is the *only* specification you get. So for zero-shot CLIP, WSP is not just a curiosity. It is a direct test of whether knowledge stated in words can be compiled into a fix in weight space.

> **Status:** this post is based on a draft manuscript with Fadi Al Machot (NMBU), *"Model, Data, or Agent? What Zero-Shot Weight-Space Programming Can Fix in CLIP."* The experiments are still being finalised, so this post is about the method, the harness and the measurement tools rather than the numbers. I'll write the results up properly when the paper is out.

## What this covers

- What weight-space programming is, and how it differs from fine-tuning, locate-and-edit methods such as ROME, task arithmetic, and closed-form weight synthesis
- Why CLIP's bilinear logit makes it an unusually clean place to study WSP: every edit splits exactly into parts that move decision thresholds and parts that re-rank images
- A closed-form derivation of what a rank-1 edit of CLIP's text projection can do, and why it comes out as ROME's update in different clothes
- The agent harness: a reasoning model behind a function-calling API, a persistent Jupyter kernel as the only tool, capability guards, context management, and an evaluator the agent never sees
- How to evaluate an editing agent with references that involve no agent and use the same information, so that the agent is never effectively grading itself
- Where WSP looks genuinely useful, and the experiments I want to run next

## Weight-space programming in one paragraph

The term comes from a November 2026 blog post by Takehi, Teoh, Zhang and Khattab at MIT CSAIL, ["Sparks of Weight-Space Programming"](https://rikiyat.github.io/blog/weight-space-programming/). They gave a frontier LLM (GPT-6 Astra) the weights of other networks. Sometimes it had no tools, and sometimes it had a Python workspace and a budget of forward passes. They asked it to read the weights (which game does this policy play?), repair them, or write new ones. The headline result was an edit to 131,072 of Qwen3.5-0.8B's roughly 0.8 billion weights, which lifted its MATH-500 score from 7.9% to 48.1%. Follow-up work came quickly. LLM agents have added classes to small image classifiers, repaired planted faults in a small vision–language model ([Edits Without Abilities](https://arxiv.org/abs/2611.39858)), and edited both CLIP towers to fix hard-negative retrieval. Critics also arrived. One careful study argues that much of the apparent "weight reading" is [local arithmetic plus dataset priors](https://arxiv.org/abs/2611.08070), not tracing information flow through the network. [Counterfactual tests](https://arxiv.org/abs/2612.07194) show that an LLM's description of a network can stay the same after its behaviour has been changed in a controlled way. Our project sits between these two camps. We ask what WSP can fix, and we build the tools to tell a genuine repair from its side effects.

### How it differs from what we already had

WSP does not introduce a new *edit operator*. Rank-1 updates, bias shifts and low-rank deltas all existed before. What is new is *who searches over edit operators*:

| Method | Who computes the update | Needs labelled data? | Needs gradients? | Unit of change |
|---|---|---|---|---|
| Fine-tuning / [LoRA](https://arxiv.org/abs/2106.09685) | optimizer | yes | yes | all weights / low-rank adapters |
| Locate-and-edit ([ROME](https://arxiv.org/abs/2202.05262), [MEMIT](https://arxiv.org/abs/2210.07229)) | closed-form solve at a located layer | one fact + key statistics | yes, to fit the target value | rank-1 (or rank-$k$) MLP update |
| [Task arithmetic](https://arxiv.org/abs/2212.04089) | addition of fine-tuned deltas | yes, upstream | yes, upstream | whole-model delta |
| Closed-form weight synthesis (e.g. [CAST](/projects/cast/)) | ridge regression | seen-class weights + embeddings | no | new classifier rows |
| **Weight-space programming** | a reasoning LLM with tools | none (knowledge-only) to some, set by the harness | no | whatever the agent decides |

The last column is what matters. In every other row, the method fixes what an edit can be. In WSP, the agent picks the edit, and what it can know and do while picking is fixed by the *harness*. The harness is therefore not plumbing around the experiment. It *is* the experimental condition, and most of this post is about building it carefully.

## Why CLIP is a good place to test it

CLIP classifies an image by comparing its embedding $f_i \in \mathbb{S}^{d-1}$ (L2-normalised, $d=512$ for ViT-B/32) with one text embedding $t_c$ per class. $t_c$ is the re-normalised mean of the class name's embeddings over $T$ prompt templates. With the learned logit scale $s$,

$$
z_{ic} = s\,\langle t_c, f_i\rangle, \qquad \hat y_i = \arg\max_c z_{ic}.
$$

Two properties make this a good testbed for WSP. First, zero-shot classification *is* specification-only editing: a class name is all the agent gets, exactly as it is all CLIP gets. Second, the logit is bilinear, so the effect of *any* edit on the logits splits exactly, whichever parameters it touched. Let $t'_c = t_c + \Delta t_c$ and $f'_i = f_i + \Delta f_i$ be the re-normalised embeddings after an edit, and $b_c$ an optional per-class bias. Then

$$
\Delta z_{ic} = \underbrace{s\langle \Delta t_c, f_i\rangle}_{\text{text side}} + \underbrace{s\langle t_c, \Delta f_i\rangle}_{\text{image side}} + \underbrace{s\langle \Delta t_c, \Delta f_i\rangle}_{\text{cross}} + \underbrace{b_c}_{\text{bias}}.
$$

Each one-sided term then splits over a set of images $\mathcal{D}$ into a part that is the same for every image and a part that varies. Let $\bar f$ be the mean image embedding and $\overline{\Delta f}$ the mean image-side change. Then

$$
s\langle \Delta t_c, f_i\rangle = \underbrace{s\langle \Delta t_c, \bar f\rangle}_{\text{text\_off}} + \underbrace{s\langle \Delta t_c, f_i - \bar f\rangle}_{\text{text\_disc}},
\qquad
s\langle t_c, \Delta f_i\rangle = \underbrace{s\langle t_c, \overline{\Delta f}\rangle}_{\text{img\_off}} + \underbrace{s\langle t_c, \Delta f_i - \overline{\Delta f}\rangle}_{\text{img\_disc}}.
$$

<img src="/diagrams/wsp-logit-decomposition.svg" alt="Exact decomposition of a weight edit's logit change in CLIP. The change splits into text-side, image-side, cross and bias terms. The text-side and image-side terms each split again into an offset part, constant across images, and a discriminative part, which varies across images. Offset parts (text_off, img_off, bias) only move decision thresholds; discriminative parts (text_disc, img_disc) re-rank images." />

The offset parts depend only on the class. They add the same constant to every image's score for that class. Within a column, $z'_{ic} - z'_{jc} = z_{ic} - z_{jc}$, so the order of images for that class is unchanged. Offsets can therefore change predictions only by moving decision thresholds. Only the discriminative parts can make a class *more separable*. This has an uncomfortable consequence for evaluation: **accuracy rewards offsets.** Push a failing class's threshold down and its accuracy can jump by tens of points, because it absorbs images from its nearest neighbours. Nothing about how well the class is separated has improved. We call this a *neighbour trade*. Our primary metric therefore credits separation instead:

$$
g = \frac{\mathrm{AUROC}_{\mathrm{nbr}}(\text{edited}) - \mathrm{AUROC}_{\mathrm{nbr}}(\text{base})}{1 - \mathrm{AUROC}_{\mathrm{nbr}}(\text{base})},
$$

where $\mathrm{AUROC}_{\mathrm{nbr}}$ is the test AUROC of the target's logit margin against its five most-confused classes. $g$ is the fraction of the remaining separation gap that an edit closes. A bias on the target alone shifts every margin by the same amount and leaves $g$ exactly at zero.

### What a text-side edit can and cannot do

In CLIP the text tower only ever processes the $C$ class prompts. A text-side edit, however elaborate, can therefore only act by changing those $C$ embeddings. It helps to see this in closed form. The pre-normalisation text embedding is $\tilde t = P^\top h$, where $h \in \mathbb{R}^{w}$ is the pooled end-of-text feature after the final layer norm and $P \in \mathbb{R}^{w\times d}$ is the text projection ($w = 512$ for ViT-B/32). Suppose we want to move the target $\tau$'s embedding by $\delta$ and leave every other class's prompt features $h_c$, stacked as rows of $H_{\mathcal R}$, as untouched as possible. Take a rank-1 update $\Delta P = v\,\delta^\top / (h_\tau^\top v)$. It gives the target exactly $\delta$. Choose $v$ to minimise the leakage $\sum_c (h_c^\top v)^2 + \lambda\lVert v\rVert^2$ subject to $h_\tau^\top v = 1$. The Lagrangian gives

$$
v \;\propto\; \big(H_{\mathcal R}^\top H_{\mathcal R} + \lambda I\big)^{-1} h_\tau .
$$

This is ROME's update, $C^{-1}k_*$ with the uncentred covariance of the "keys" it must not disturb. Here the keys are the rest classes' prompt features. When the number of rest-prompt rows $(C-1)T$ is below $w$ and $\lambda \to 0$, leakage is exactly zero. With many templates or classes the problem becomes least-squares, and $\lambda$ trades leakage against the size of the edit.

```python
import torch

@torch.no_grad()
def rank1_text_projection_edit(P, H_rest, h_tau, delta, lam=1e-3):
    """Closed-form rank-1 edit of CLIP's text projection (embedding = h @ P).

    Moves the target's pre-normalisation embedding by exactly `delta` while
    minimising leakage onto the rest-class prompt features (ROME-style C^{-1} k).

    P      : (w, d)  text projection
    H_rest : (n, w)  pooled EOT features of all rest-class prompts, n = (C-1)*T
    h_tau  : (w,)    pooled EOT feature of the target (template mean)
    delta  : (d,)    desired change of the target's embedding before normalisation
    """
    w = P.shape[0]
    C = H_rest.T @ H_rest + lam * torch.eye(w, dtype=P.dtype, device=P.device)
    v = torch.linalg.solve(C, h_tau)                  # whitened "key" direction
    return P + torch.outer(v, delta) / (h_tau @ v)    # h_tau @ P' == h_tau @ P + delta
```

The corollary matters more than the code. For a single target, the best a text-side edit can achieve is *some new $t_\tau$*. That is exactly what a freely fitted text embedding achieves. A text-side WSP edit is therefore, at best, a prompt written in weight form. It is a powerful prompt, because it is not limited to vectors that some string of words maps to, but it is still a prompt. Image-side edits differ in kind. They change $f_i$ for every image, and can in principle add information if the edited block computes something from the residual stream that the frozen output does not expose linearly. We test that directly. We fit a linear probe on base and on edited image features and compare the target's test AUROC under a paired bootstrap. An edit counts as adding no information if the 95% interval of that difference lies inside $\pm 0.02$.

## The harness is the experiment

Since the harness fixes what the agent can know, every design decision below is also a decision about the experimental condition. Our main regime is *knowledge-only*. The agent receives the task's class names, the target class and the weights. It may run the text tower, but it runs no image forward passes and never sees the test split. It may edit the surface we call *both*: the text projection and the MLP of text block 11, plus the visual projection and the attention and MLP of image block 11.

<img src="/diagrams/wsp-harness.svg" alt="Architecture of the weight-space programming harness. A reasoning LLM calls two tools through a function-calling API: python, which runs code in a persistent sandboxed Jupyter kernel, and submit_edit, which ends the episode. The kernel holds CLIP's weights, class names and the target. The text tower can run, image forward passes and autograd are blocked, and there is no network. Submitted weight deltas go to a validator, then to a hidden evaluator on the test split that computes the discrimination gain, the logit decomposition and the probe information gain. Agent-free references, namely the diagnostic ladder and the gradient oracles, are scored by the same evaluator." />

### 1. Model and inference configuration

The editor is an OpenAI Sol-family reasoning model at `reasoning.effort = "high"`, driven through the Responses API with function calling. Two API details matter more for agentic work than they first appear to.

- **Reasoning state across tool calls.** A reasoning model's chain of thought is returned as reasoning items. If you rebuild the conversation by hand and drop them, the model re-derives its analysis of the weights after every tool result. That costs tokens and, worse, loses its working hypotheses. Chaining turns with `previous_response_id` keeps those items on the server side. For stateless or zero-retention deployments, you can request `reasoning.encrypted_content` and pass it back yourself.
- **Strict tool schemas.** Setting `"strict": true` on a function definition constrains the arguments to the JSON schema. That removes a whole class of parsing failures from long episodes. A malformed call at turn 37 of 40 is an expensive way to lose a run.

### 2. A minimal tool surface

The agent has exactly two tools. Every extra tool is another channel for information, and that would blur what "knowledge-only" means.

```python
import json, os
from openai import OpenAI

client = OpenAI()
MODEL = os.environ["WSP_MODEL"]  # pin a dated snapshot; never a floating alias

TOOLS = [
    {
        "type": "function",
        "name": "python",
        "description": (
            "Run Python in a persistent kernel. Preloaded: `model` (CLIP ViT-B/32), "
            "`class_names`, `target`, `editable` (names of editable parameters). "
            "Autograd is disabled and no images are available. Output is truncated; "
            "print summaries (norms, spectra, cosine tables), not raw matrices."
        ),
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "submit_edit",
        "description": (
            "Submit the final edit and end the episode. `variable` names a "
            "dict[str, Tensor] of weight deltas in the kernel, keyed by parameter name."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "variable": {"type": "string"},
                "rationale": {"type": "string"},
            },
            "required": ["variable", "rationale"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]
```

The episode loop is a plain ReAct-style controller. It calls the model, executes any function calls, returns the outputs keyed by `call_id`, and repeats until `submit_edit` arrives or the turn budget runs out. Note that `instructions` are not carried over by `previous_response_id`, so they are re-sent on every turn.

```python
def run_episode(kernel, instructions: str, task: str, max_turns: int = 40):
    kwargs = dict(model=MODEL, instructions=instructions, tools=TOOLS,
                  reasoning={"effort": "high"})
    response = client.responses.create(input=task, **kwargs)

    for _ in range(max_turns):
        calls = [item for item in response.output if item.type == "function_call"]
        if not calls:  # the model replied in prose; steer it back to the tools
            next_input = [{"role": "user",
                           "content": "Continue with the tools; finish with submit_edit."}]
        else:
            next_input = []
            for call in calls:
                args = json.loads(call.arguments)
                if call.name == "submit_edit":
                    return kernel.fetch_deltas(args["variable"]), args["rationale"]
                next_input.append({
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": truncate(kernel.run(args["code"]), limit=8_000),
                })
        response = client.responses.create(
            input=next_input, previous_response_id=response.id, **kwargs)

    return None, "turn budget exhausted"


def truncate(text: str, limit: int) -> str:
    """Keep the head and tail of long tool output; the middle is rarely the point."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n... [{len(text) - limit} chars truncated] ...\n{text[-half:]}"
```

### 3. A persistent kernel, not a stateless `exec`

Real weight analysis is incremental. The agent computes an SVD of the visual projection, caches the class embeddings, builds a cosine table of the target's neighbours, and then reasons over those objects for twenty turns. A stateless sandbox would force it to recompute everything, or to serialise its state into the context. A Jupyter kernel driven by `jupyter_client` gives persistent state, interrupts and timeouts almost for free:

```python
import re
from jupyter_client.manager import start_new_kernel

ANSI = re.compile(r"\x1b\[[0-9;]*m")

class Kernel:
    def __init__(self, bootstrap: str, timeout: float = 120.0):
        self.km, self.kc = start_new_kernel(kernel_name="python3")
        self.timeout = timeout
        self.run(bootstrap)  # load weights, apply capability guards

    def run(self, code: str) -> str:
        out = []
        def hook(msg):
            kind, content = msg["msg_type"], msg["content"]
            if kind == "stream":
                out.append(content["text"])
            elif kind in ("execute_result", "display_data"):
                out.append(content["data"].get("text/plain", "") + "\n")
            elif kind == "error":
                out.append(ANSI.sub("", "\n".join(content["traceback"])))
        try:
            self.kc.execute_interactive(code, timeout=self.timeout,
                                        output_hook=hook, store_history=False)
        except TimeoutError:
            self.km.interrupt_kernel()
            # Drain the interrupted cell's reply, or ipykernel aborts the next request.
            self.kc.get_shell_msg(timeout=30)
            out.append(f"\n[interrupted after {self.timeout:.0f}s]")
        return "".join(out)
```

The kernel runs in a container with no network, read-only mounts, and CPU and memory limits. The dataset images are simply not mounted, which is the strongest guarantee of "no image forward passes" you can get.

### 4. Capability guards, and why they are not the real guard

"Gradient-free" has to be enforced, not just requested. The bootstrap turns off grad mode globally and replaces the obvious entry points to gradient-based optimisation:

```python
import torch

torch.set_grad_enabled(False)  # no autograd graph is recorded

def _no_autograd(*_, **__):
    raise RuntimeError("Gradient-based optimisation is disabled in this environment.")

torch.Tensor.backward = _no_autograd
torch.autograd.backward = _no_autograd
torch.autograd.grad = _no_autograd
for _name in ("SGD", "Adam", "AdamW", "LBFGS", "RMSprop"):
    setattr(torch.optim, _name, _no_autograd)
```

This is a soft guard. A determined agent could re-enable grad mode, call `torch.func`, or hand-write backpropagation for a linear layer. The *hard* guard is informational. With no labelled images in the namespace there is no loss to descend, so no amount of clever differentiation turns into supervised fitting. This is the general lesson. When you sandbox an agent for a scientific claim, restrict what it can *know* rather than only what it can *call*, because tool restrictions leak and missing information does not.

The editable surface is defined by parameter-name predicates, and the size is checked against the paper:

```python
import clip

SURFACES = {
    "text": lambda n: n == "text_projection"
                      or n.startswith("transformer.resblocks.11.mlp."),
    "image": lambda n: n == "visual.proj"
                       or n.startswith(("visual.transformer.resblocks.11.attn.",
                                        "visual.transformer.resblocks.11.mlp.")),
}
SURFACES["both"] = lambda n: SURFACES["text"](n) or SURFACES["image"](n)

model, _ = clip.load("ViT-B/32", device="cpu")
n_editable = sum(p.numel() for n, p in model.named_parameters() if SURFACES["both"](n))
assert n_editable == 9_839_872  # 2,361,856 text + 7,478,016 image
```

### 5. Context engineering

A context window of about a million tokens tempts you to just print the weights. One $768 \times 3072$ MLP matrix printed as text runs to millions of tokens, so that fails immediately. It is also the wrong level of abstraction for the model to reason at. Three things helped:

- **Truncate tool output at the harness**, keeping the head and tail (above), so that one careless `print(W)` cannot wipe out the working context.
- **Instruct summaries over dumps.** The tool description itself steers the model toward norms, singular-value spectra and cosine tables between class embeddings. These are the quantities a human would inspect too.
- **Keep a byte-stable prefix.** The instructions and tool schemas are identical across all targets and repeats, and the target-specific task goes last. Provider-side prompt caching then hits on the shared prefix for every episode, which matters when you run hundreds of 40-turn episodes.

### 6. Submission, validation, and a hidden evaluator

The edit leaves the kernel as weight deltas serialised with `safetensors`. It is validated (every key on the editable surface, shapes matching, all values finite) and applied in a separate process. The agent never sees a score. This is deliberate. Any metric the agent can query becomes something it can optimise against, and a test split it can probe stops being a test split. Each target gets three repeats with a 40-turn budget, because decoding is stochastic and a single episode is one sample, not a measurement. Full transcripts are logged, including every tool call and its output. The transcript is data: it is how we later work out which edit came from which line of reasoning.

## Evaluating an agent you can't trust to grade itself

Here is the hardest methodological problem. To say that an agent *failed* to fix a class, you need to know that a fix existed, and you need to know it without asking the agent. We separate the *instrument* from the *subject*:

1. **A diagnostic ladder, with no agent involved.** A sequence of restricted linear fixes is fitted with labels on frozen CLIP features, ordered by how much freedom each has. The steps are a per-class bias, the best paraphrase of the class name, an ensemble of LLM-written descriptions, a freely fitted target text embedding, a linear map on image embeddings, and linear probes as a ceiling. A failing class takes the label of the first step that recovers it. The steps sort failures into three groups. In *prompt-reachable* failures, words alone would fix the class. In *embedding-only* failures, a separating direction exists but finding it takes labelled images. In *not linearly fixable* failures, the frozen features do not separate the class.
2. **Gradient oracles on the actual weights.** Each weight surface (text, image, both, visual projection alone, offsets) is fine-tuned with labelled data under a KL constraint that keeps the other classes stable. The result is a *fixability profile* per class: what an edit restricted to that surface *could* achieve with data.
3. **Baselines matched on information.** The knowledge-only agent sees no images. Its fair comparison is therefore a prompt baseline that also sees none, such as an ensemble of class descriptions in the spirit of [CuPL](https://arxiv.org/abs/2209.03320). An image-trained oracle would not be a fair comparison.

With those three in place, a failed edit can be attributed to a cause. If no oracle can fix a class, the limit is the *model*. If oracles fix it only with labelled data, the limit is the *information budget*. If words already fix it but the agent didn't, the limit is the *agent*. I think this structure carries over to agent evaluation in general. Build a reference that involves no agent and uses the same information, measure what an action *does* rather than where it lands, and never let the agent anywhere near the scoring.

## What the preliminary picture looks like

Without going into numbers, a few qualitative patterns have held up so far. Without images, the agent's edits are small and low-rank, usually at the two output projections. Most of their effect is on offsets. They raise the target's accuracy by trading with its neighbours rather than by separating it better. None of them adds linearly decodable image information. The runs that *do* improve discrimination have one thing in common. The agent has written a visual description into the target's text embedding: a prompt in weight form, exactly as the rank-1 analysis above predicts. Where words are enough, a plain description ensemble is the stronger tool. The gradient oracles also point to something I didn't expect. Restricted to the text tower, the image tower or the projection, they close about the same share of the gap within each failure group. So *where* an edit lands does not tell you *why* the class failed. This mirrors [Hase et al. (2023)](https://arxiv.org/abs/2301.04213), who found that causal localisation in language models does not predict where editing works.

## What WSP can actually offer

Even with those caveats, I came out of this project more interested in WSP, not less. My reasons are these.

- **Precision repair of obstacles.** Some failures are obstacles in the existing weights rather than missing features: calibration offsets, or "attractor" classes that soak up predictions. The fix often fits in a handful of parameters. An agent with a specification can apply it without a training pipeline, a dataset loader or a GPU. The resulting delta is a reviewable artefact, a rank-1 update with a written rationale, not an opaque checkpoint.
- **An interpretability instrument, with a functional readout.** Asking an agent to edit a model is a strong way to stress-test its account of the model. That works only if you measure an edit by what it does to the logits, through the offset versus discriminative split, and not by which parameters it touched.
- **The information budget as a dial.** Knowledge-only is one end of a range. Next come unlabelled images through a budget of forward passes, then a few labelled shots, then full supervision. Seen this way, WSP is a test-time compute method: the agent spends reasoning tokens where SGD would spend gradient steps. The experiment I most want to run next gives the agent a forward-pass budget on *unlabelled* images. That is the regime where an embedding-only failure might become reachable without labels.
- **A harness that works with any model.** The kernel and `submit_edit` are just tools, so exposing them as a [Model Context Protocol](https://modelcontextprotocol.io) server lets any MCP-capable client act as the editor. That turns "can Sol do this?" into a controlled comparison across models and providers, with the sandbox, budgets and evaluator held fixed.
- **A continuum with closed-form methods.** [CAST](/projects/cast/) synthesises classifier weights in closed form with no gradients. In a sense it is weight-space programming with a fixed program. LLM-driven WSP *searches over such programs*. The rank-1 derivation above suggests a useful hybrid: let the agent choose the target direction $\delta$ from what it knows, and let a closed-form solver handle the leakage constraint it would otherwise approximate by hand.
- **A security surface.** A harness that can repair a model can also plant a backdoor in it, with no training run to audit. Weight diffs, edit provenance and functional decompositions like the one above are going to matter for model supply chains, whatever happens to WSP as a research programme.

## Key takeaway

Weight-space programming replaces the optimizer with a reasoning model working inside a tool loop. That moves the hard engineering from the training script to the harness: which tools the agent gets, what is in its namespace, what it can never see, and how its edits are scored. On CLIP, the bilinear logit makes those edits unusually legible. Every change splits exactly into threshold shifts and genuine re-ranking. A text-side edit is, provably, a prompt in weight form at best. Evaluation against an agent-free ladder and gradient oracles at matched information separates three causes of failure: the model, the data and the agent. Whether WSP becomes a practical repair tool or stays a sharp scientific instrument, building it properly turned out to be one of the most instructive exercises in LLM-agent engineering I've done.
