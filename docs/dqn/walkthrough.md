# DQN code walkthrough

This is a teaching companion to [plan.md](plan.md), grounded in
[dqn.py](../../explore_bench/dqn.py). Cover one small connected piece per
conversation, with a runnable tensor demonstration when it helps. Explain
the data, dimensions, caller, operation, and consumer. Presenting a lesson
does not mean Chris has confirmed understanding; questions can change the pace.

The network, replay buffer, learning loop, and evaluation pipeline are
implemented. The first Ada pilot uses float16 map storage and 10,000 replay
slots. The earlier demonstrations teach tensor operations, and the later
training lessons follow the live pipeline from reset to score.

## Route through the code

| Lesson | Code and PyTorch concepts | Purpose |
|---|---|---|
| 1 (presented in chat) | `SpatialBlock`, `nn.Module`, `__init__`, `super`, `self`, `nn.Sequential`, `forward`, tensor dimensions | Distinguish building layers from executing them |
| 2a and 2b (presented in chat) | `nn.Conv2d`, weights/biases, channels, kernels, padding, `nn.ReLU`; `_orthogonal`, `gain`, `nn.init` | Calculate a small filter example, then explain how parameters start |
| 3 (presented in chat) | Encoder portion of `QNetwork.__init__`, `nn.ModuleList`, `nn.MaxPool2d`, encoder loop, `enumerate`, saved skips | Follow one robot from 64 x 64 to 4 x 4 |
| 4a and 4b (presented in chat) | `nn.Linear`, `F.relu`, `nn.LayerNorm`; then tensor indexing, `None`, `.expand`, `torch.cat` | Process extra inputs, then join the summary to spatial features |
| 5 (next network lesson) | `@staticmethod`, `_double`, `F.interpolate`, `align_corners`, `zip`, `reversed`, slicing, final 1 x 1 convolution, `.squeeze` | Follow decoding and recover the 64 x 64 scores |
| 6 | `.ndim`, `.shape`, `.device`, `.to`, float32; `torch.from_numpy`/`as_tensor` at the call boundary; `.parameters`, gradient, `.backward`, `no_grad`, `.eval`, `.state_dict` | Explain input checks, learning mechanics, inference, and saving |
| 7 | `actor_inputs`, `action_cell`, `action_index`, `qmap_cell`, `frontier_qmap`, `masked_argmax`, `request`; shared session methods | Trace observation to scores to a legal goal and one executed step |
| Replay (implemented) | `ReplayBuffer`, `append_step`, `ReplayBatch`, `sample` | Follow two robots through one step and get a batch for the learner |
| [Learning loop](#training-lesson-1-one-trip-through-the-training-loop) | `train_dqn`, `collect_actions`, `WorldBatch` | Follow the initial scan, action, move, reward, and reset |
| [Q-learning update](#training-lesson-2-how-one-saved-action-changes-the-weights) | `learning_targets`, `update_network` | Work through one prediction, target, loss, and optimizer step |
| [Evaluation](#training-lesson-3-from-weights-to-a-benchmark-score) | `DQNController`, `validate`, `select`, `evaluate`, `score` | Follow a checkpoint from training to the report |

## Lesson 1: construction and execution

Start with one hypothetical robot observation: eight 64 x 64 layers of map
information. A PyTorch **tensor** is a multidimensional array of numbers.
The input shape is `[1, 8, 64, 64]`, ordered as
`[batch, channels, rows, columns]`. The leading 1 means one observation.
The eight channels have the fixed meanings defined by the observation builder.
Later channels are learned features whose meanings are not assigned by hand.

`SpatialBlock` is a reusable class for processing a spatial feature grid.
It inherits from `nn.Module`, PyTorch's base class for neural network pieces.
An instance is one concrete block with its own layers and weights.

```python
block = SpatialBlock(8, 32)  # construct a block with 8 input and 32 output channels
features = block(maps)      # execute it on a tensor of map observations
```

These lines do different work:

- `__init__` constructs the layers. `self` is this particular block;
  `super().__init__()` sets up its `nn.Module` bookkeeping. Assigning the
  layers as child modules lets PyTorch find their learned parameters, move
  them between devices, and save/load them.
- `self.layers = nn.Sequential(...)` registers an ordered pipeline: first
  convolution, ReLU, second convolution, ReLU. Each output becomes the next
  layer's input. A convolution applies learned filters across the grid; ReLU
  applies `max(0, x)` to each response. Lesson 2 explains these numerically.
- `_orthogonal(...)` sets the starting weights and biases during construction.
  `gain` scales the initial weights. It does not perform a learning update.
- Calling `block(maps)` goes through PyTorch's module call machinery to
  `SpatialBlock.forward(maps)`, which executes `self.layers(maps)`. Calling
  modules this way also preserves PyTorch's hooks; use it rather than directly
  calling `.forward(...)` in ordinary inference/training code.

### Where it connects

`QNetwork.__init__` constructs the first encoder with `SpatialBlock(8, 32)`.
During `QNetwork.forward`, the encoder loop executes `encoder(encoded)`.
That invokes this block's `forward`, and the returned feature tensor becomes
both a saved skip connection and the input to pooling, before the next encoder:

```text
QNetwork.forward
  -> encoder(encoded)
  -> SpatialBlock.forward
  -> Sequential: Conv2d -> ReLU -> Conv2d -> ReLU
  -> returned features -> saved skip and pooling -> next encoder
```

Each block instance has its own parameters, even when two instances have the
same channel counts. The selected sharing is between robots using the same
overall network; the encoder stages do not all share one set of weights.

### Demonstration run

This runs the existing block on synthetic zeros, without a simulator episode
or a training update. The zeros make the example about dimensions and module
registration, not learned feature quality.

```python
import torch
from explore_bench.dqn import SpatialBlock

torch.set_num_threads(1)
block = SpatialBlock(8, 32)
values = torch.zeros(1, 8, 64, 64)
print("input:", tuple(values.shape))
with torch.no_grad():
    for layer in block.layers:
        values = layer(values)
        print(type(layer).__name__ + ":", tuple(values.shape))
print("first convolution weights:", tuple(block.layers[0].weight.shape))
print("registered parameter names:", list(dict(block.named_parameters())))
print("learned parameters in this block:", sum(p.numel() for p in block.parameters()))
```

Observed output:

```text
input: (1, 8, 64, 64)
Conv2d: (1, 32, 64, 64)
ReLU: (1, 32, 64, 64)
Conv2d: (1, 32, 64, 64)
ReLU: (1, 32, 64, 64)
first convolution weights: (32, 8, 3, 3)
registered parameter names: ['layers.0.weight', 'layers.0.bias', 'layers.2.weight', 'layers.2.bias']
learned parameters in this block: 11584
```

The grid dimensions stay fixed because each 3 x 3 convolution uses padding 1
and the default stride 1. ReLU leaves the shape unchanged. The 32 output
channels are 32 learned feature maps for the same observation. In this block,
there are 11,584 trainable numbers, including biases.

`torch.no_grad()` suppresses recording the calculation history needed for
gradients in this demonstration. It does not set the weights to zero or train
the block. Detailed gradient mechanics belong to lesson 6.

Next starting point: calculate one small convolution, explain why its weight
array includes every input channel, then connect that to ReLU and initialization.

## Lesson 2a: when convolutions shrink, and what filters calculate

Chris remembered convolution shrinking the grid. This is correct for MAPPO's
encoder. Its first default convolution uses kernel 8, stride 4, padding 0,
which changes a 64 x 64 input to 15 x 15. Our DQN uses kernel 3, stride 1,
padding 1, preserving 64 x 64; pooling performs the reduction to 32 x 32.

For the default dilation 1 used here, each spatial dimension follows:

```text
output = floor((input + 2 * padding - kernel_size) / stride) + 1
DQN:   floor((64 + 2 - 3) / 1) + 1 = 64
MAPPO: floor((64 + 0 - 8) / 4) + 1 = 15
```

The kernel is the filter's spatial window. Stride is how far that window moves
between positions. Padding adds a border (zeros here), allowing filters to
process edge positions while preserving size for these settings. Channel
count and spatial grid size are separate dimensions.

In `nn.Conv2d(8, 32, 3, padding=1)`, 8 is the number of input channels,
32 is the number of output feature maps, and 3 means a 3 x 3 window. Each
output filter sees all eight input channels. Its weights therefore have shape
[32, 8, 3, 3], with 32 additional bias values. A bias is a learned offset
added to a filter's weighted sum.

A hypothetical one-channel example makes the arithmetic visible. Take this
patch and a filter with nine weights equal to 1 and bias 0:

```text
1 2 3
4 5 6     -> multiply matching entries and add -> 45
7 8 9
```

One patch produces one response. Moving the same filter across the input
produces an output feature map. In the real first layer, contributions from
eight such input-channel windows are added, then the filter's bias is added.
The 32 filters have different learned weights, so they can respond to
different patterns. We do not assign each filter a meaning by hand.

ReLU is `max(0, response)`: a response of 45 remains 45, and -45 becomes 0.
It is an elementwise nonlinear operation: changing the sign can change which
responses pass into the next convolution. ReLU preserves all tensor dimensions.
It acts on hidden features; the final Q output has no ReLU.

### Demonstration run

```python
import torch
from torch import nn

torch.set_num_threads(1)
image = torch.zeros(1, 1, 64, 64)
with torch.no_grad():
    print("DQN-style conv:", tuple(nn.Conv2d(1, 1, 3, padding=1)(image).shape))
    print("Same kernel, stride 2:", tuple(nn.Conv2d(1, 1, 3, padding=1, stride=2)(image).shape))
    print("MAPPO first conv settings:", tuple(nn.Conv2d(1, 1, 8, stride=4)(image).shape))
    print("DQN pooling:", tuple(nn.MaxPool2d(2)(image).shape))
    patch = torch.arange(1, 10, dtype=torch.float32).reshape(1, 1, 3, 3)
    filter_layer = nn.Conv2d(1, 1, 3, bias=False)
    filter_layer.weight.fill_(1)
    print("All-ones filter on 1..9:", filter_layer(patch).item())
    filter_layer.weight.fill_(-1)
    response = filter_layer(patch)
    print("All-negative-ones filter:", response.item(), "after ReLU:", torch.relu(response).item())
```

Observed output:

```text
DQN-style conv: (1, 1, 64, 64)
Same kernel, stride 2: (1, 1, 32, 32)
MAPPO first conv settings: (1, 1, 15, 15)
DQN pooling: (1, 1, 32, 32)
All-ones filter on 1..9: 45.0
All-negative-ones filter: -45.0 after ReLU: 0.0
```

The demonstration deliberately uses one input and one output channel to
isolate spatial resizing. It sets weights by hand to make arithmetic
predictable; the production block starts with `_orthogonal` instead.
Next lesson: explain that initialization helper, `gain`, weights and biases
before following the encoder through its pooling stages.

## Concept checkpoint: network and learner

Convolution is one kind of operation inside the neural network. The complete
`QNetwork` includes both feature processing and the final Q-value output.
Q-learning uses rewards and next observations to update that network.
Those updates train both the feature filters and the scoring layers together.
See the [training update](#training-lesson-2-how-one-saved-action-changes-the-weights)
for a numerical example and the code that calculates each target.

## Lesson 2b: how the weights start

Inside `SpatialBlock.__init__`, each `nn.Conv2d(...)` constructs a layer, then
`_orthogonal(layer, gain)` replaces its default starting parameters with the
initialization scheme selected for this project:

```python
def _orthogonal(layer, gain):
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer
```

- The leading underscore in `_orthogonal` is a Python naming convention for
  an internal helper. It does not make the function inaccessible.
- `layer.weight` holds the trainable filter coefficients (or the linear
  layer's weights). For the first convolution it has shape [32, 8, 3, 3].
- `nn.init.orthogonal_` treats the trailing filter dimensions as one vector.
  For the first convolution that is 32 vectors of 72 numbers. It starts those
  vectors in orthogonal directions, scaled by `gain`. Orthogonal means their
  pairwise dot products are zero, up to floating-point error. For shapes with
  more rows than columns, PyTorch instead makes the columns orthogonal.
  This is a structured random starting point, not learned knowledge about maps.
- The trailing underscore in PyTorch's `orthogonal_` and `zeros_` names means
  they modify the existing tensor in place. These initialization functions
  avoid recording a gradient history for their modifications.
- `layer.bias` is the learned offset added to each response. The helper starts
  these offsets at zero. The `if` also permits layers constructed with no bias.
- `return layer` returns the same layer object so it can be placed inside
  `nn.Sequential(...)`; it does not execute the layer on an observation.

`gain = np.sqrt(2.0)` is approximately 1.414. It scales the starting weights
for layers followed by ReLU. ReLU suppresses negative responses; this scale
helps compensate for the reduction in signal magnitude when passing through
many layers. It is an initialization convention, not a guarantee of learning
or of exact variance preservation for our actual inputs. The final Q layer
uses gain 1 because it has no ReLU afterward. This matches the chosen D2g
recipe; hidden-layer initialization follows the existing MAPPO implementation.

### Demonstration results

With a separately constructed `SpatialBlock(8, 32)` and a synthetic observation:

```text
Numbers per first-layer filter: 72
First filter length: 1.414213
Largest absolute dot product between different filters: 0.000000
All first-layer biases zero: True
Weights identical after forward pass: True
Output shape: (1, 32, 64, 64)
```

The printed zero is rounded to six decimal places. The demonstration flattened
the filter weights, checked lengths and pairwise dot products, then compared a
copy of the weights before and after `block(...)`. A forward pass computes
features with the current weights. Training will later calculate an error
and apply an update to change them.

## Lesson 3: encoder blocks, pooling, and saved skips

In `QNetwork.__init__`, `nn.ModuleList` registers five `SpatialBlock` instances
with channel mappings 8->32, 32->64, 64->128, 128->128, and 128->128.
Registration lets PyTorch discover their parameters for saving, device moves,
and future training. Unlike `nn.Sequential`, the `ModuleList` does not itself
define a forward calculation: our loop determines how the blocks run and
inserts pooling between them. A plain Python list containing only these
modules would not register them as children of the network.

`self.pool = nn.MaxPool2d(2)` constructs a fixed operation that takes the
maximum of each non-overlapping 2 x 2 patch (the default stride is also 2).
It operates separately within each channel and sample, halving rows and
columns while retaining the number of channels. It has no learned parameters.

The actual loop in `QNetwork.forward` is:

```python
skips = []
encoded = maps
for index, encoder in enumerate(self.encoders):
    encoded = encoder(encoded)
    skips.append(encoded)
    if index < len(self.encoders) - 1:
        encoded = self.pool(encoded)
```

`enumerate` supplies both the zero-based position and the block at that
position. The call `encoder(encoded)` invokes `SpatialBlock.forward`.
`skips.append(encoded)` stores that block's output tensor before pooling.
It retains a reference to the tensor, not a detached copy. These are
per-observation feature tensors, so an ordinary Python list is appropriate.
The encoder blocks themselves belong in a `ModuleList` because they contain
the learned parameters.

The condition pools after indices 0 through 3, stopping at the selected 4 x 4
representation after index 4. There are five blocks and four pooling steps.

### Observed shape demonstration

On one synthetic observation of shape [1, 8, 64, 64], the existing encoder
produced the following shapes. Batch dimension 1 is omitted in the table.

| Block index | Saved features: channels x rows x columns | After pooling |
|---|---|---|
| 0 | 32 x 64 x 64 | 32 x 32 x 32 |
| 1 | 64 x 32 x 32 | 64 x 16 x 16 |
| 2 | 128 x 16 x 16 | 128 x 8 x 8 |
| 3 | 128 x 8 x 8 | 128 x 4 x 4 |
| 4 | 128 x 4 x 4 | No further pooling |

Runnable demonstration:

```python
import torch
from explore_bench.dqn import QNetwork

torch.set_num_threads(1)
network = QNetwork(50)
encoded = torch.zeros(1, 8, 64, 64)
skips = []
with torch.no_grad():
    for index, encoder in enumerate(network.encoders):
        encoded = encoder(encoded)
        skips.append(encoded)
        print("encoder {} / saved skip: {}".format(index, tuple(encoded.shape)))
        if index < len(network.encoders) - 1:
            encoded = network.pool(encoded)
            print("  pooled:", tuple(encoded.shape))
```

Reducing the feature grid lets later filters combine information over larger
areas of the original input. Pooling also discards responses within each
patch. Saving features before pooling gives the decoder access to finer
spatial detail when it later returns to those grid dimensions.

All five block outputs enter `skips`, but the decoder uses `skips[:-1]` in
reverse order: indices 3, 2, 1, 0, with spatial sizes 8, 16, 32, 64 per side.
The final index-4 tensor is already the main compressed representation; it
joins the non-map summary before decoding. Lesson 5 will trace that exact
skip consumption. These operations resize internal features; they do not
change the simulator's map or move a robot.

## Clarification: feature maps and spatial blocks in plain language

A feature map is a grid of responses produced by a learned filter. Think of
several overlays describing the same area, each highlighting a different
pattern. Wall-like patterns or openings are hypothetical possible responses;
we do not assign those meanings, and the network is not trained yet.
`SpatialBlock(8, 32)` turns eight input layers into 32 feature maps using one
filtering/ReLU stage, then refines those 32 maps with another stage. Every
grid stays the same size within that block. Pooling subsequently shrinks it.

## Lesson 4a: the non-map summary branch

The map encoder has produced [batch, 128, 4, 4] features. The other branch
starts with [batch, 50] for the default configuration: eight candidate map
patches with five values each, eight radio-status values, and two robot
identity values. These are the complete non-map MAPPO actor inputs selected
in D2a. `non_map_size` records the number expected by this particular network;
it is 50 for that configuration, and may differ with candidate count.

Construction creates the two learned modules:

```python
self.summary_linear = _orthogonal(nn.Linear(non_map_size, 128), np.sqrt(2.0))
self.summary_norm = nn.LayerNorm(128)
```

The first line constructs the linear layer and initializes it with the helper
already covered in lesson 2b. The second creates layer normalization. Neither
line processes an observation yet. The forward call does:

```python
summary = self.summary_norm(F.relu(self.summary_linear(other)))
```

Read inside outward:

1. `nn.Linear(50, 128)` produces 128 weighted combinations of the 50 inputs.
   Every output can use all 50 values and has its own learned bias offset.
   The weights have shape [128, 50], and biases [128]. This gives 6,528
   parameters. The operation re-expresses the existing information; it does
   not provide new observations of the environment.
2. `F.relu` applies the same elementwise `max(0, x)` operation as `nn.ReLU`.
   Here it is called as a function. `nn.ReLU()` is a module object convenient
   for inclusion in a `Sequential` container. Neither form learns parameters.
3. `nn.LayerNorm(128)` centers and rescales the 128 values within each sample,
   then applies learned per-value scales and offsets (256 parameters). It
   helps control hidden-feature magnitudes. It does not mix different robots'
   samples. Its learned scales/offsets mean the final summary need not always
   have zero mean and unit variance after training.

The result is a vector of 128 learned features per observation, shape
[batch, 128]. These features have no spatial rows/columns yet. They need not
be positive: layer normalization follows the ReLU.

### Hand-checkable linear example

Use a hypothetical smaller layer with input [1, 2, 3] and two outputs. Pick
its weights and biases by hand for demonstration:

```text
output 0 =  2*1 + 0*2 - 1*3 + 1 = 0
output 1 = -1*1 + 1*2 + 0*3 + 0 = 1
```

PyTorch's `nn.Linear(3, 2)` produced [[0.0, 1.0]] with those settings.
The real `nn.Linear(50, 128)` follows the same arithmetic with more inputs
and more output units. Each output unit has its own weighted combination.

On the actual summary branch, a synthetic one-sample input confirmed:

```text
input: (1, 50)
linear weights: (128, 50)
linear biases: (128,)
linear output: (1, 128)
after ReLU: (1, 128)
after LayerNorm: (1, 128)
```

All three operations leave the number of samples unchanged. This is a
demonstration of arithmetic and shapes, not learning. Next we will turn the
128-value vector into 128 constant 4 x 4 planes and concatenate it with the
128 spatial feature maps, producing [batch, 256, 4, 4] before fusion.

Lesson 4b was presented in chat. `None` adds two length-one dimensions,
`.expand` makes each summary value available at every 4 x 4 position,
and `torch.cat(..., dim=1)` joins the channels. The fusion block learns to
combine those 256 features, giving the decoder 128 channels at 4 x 4.

## Replay: from one world step to a batch

[ReplayBuffer](../../explore_bench/replay.py) is ordinary Python and NumPy.
The Q-network is the PyTorch part. The connection looks like this for one
training world. The implemented [collector](../../explore_bench/dqn_training.py)
does the same work across all configured worlds:

```python
actor = world.current[0]                     # save what the robots see before moving
result = world.step(request(actions, actor)) # move, sense, and earn rewards
replay.append_step(actor, actions, result)    # add one experience per robot
batch = replay.sample(batch_size, rng)         # draw experience for an update
```

1. `ReplayBuffer.__init__` allocates one array per field. For example, the
   input map array has shape `[capacity, 8, 64, 64]`. Slot 0 in every array
   belongs to the same experience. `len(replay)` counts occupied slots.
2. `append_step` calls `actor_inputs` on the before and final observations.
   In a two-robot world it writes two slots. At a time cap
   `TrainingWorld.step` also returns a reset observation. The two replay
   slots use the final observation from the episode that earned the reward.
   The collector uses the reset observation for its next decision.
3. `np.packbits` compresses the next mask by putting eight yes-or-no flags
   in a byte. A 64 x 64 mask has 4,096 flags and takes 512 bytes in a slot.
   The row-major index stays aligned with the Q-map. For example, flat
   action 64 is the first column of row 1, counting from zero.
4. `sample` picks distinct slots within a batch. `np.unpackbits` recovers
   the mask, and the maps are returned as float32. `ReplayBatch` groups the
   arrays by name so the learner can use `batch.maps` and `batch.other`
   to score the current observation, then read the score at
   `batch.actions`. The next mask limits which future scores can
   contribute to the learning target.

For a hypothetical capacity of three, the first two-robot step fills slots
0 and 1. The next step writes to slots 2 and 0. The next sample can draw from
the three newest robot experiences. If a sample has size two, the input maps
have shape `[2, 8, 64, 64]` and the next mask has shape `[2, 64, 64]`.

## Research foundations

- Mnih et al. (2015) describe minimizing error on experience samples “drawn
  uniformly at random from the pool of stored samples.” Algorithm 1 combines
  epsilon-greedy action collection, experience replay, and a periodically
  refreshed target network. Our observations are robot maps and radio features.
  Our actions are masked frontier locations. Both robots use the same weights.
  [Mnih et al., Algorithm 1](https://web.stanford.edu/class/psych209/Readings/MnihEtAlHassibis15NatureControlDeepRL.pdf)
- Yamauchi describes frontiers as “regions on the boundary between open space
  and unexplored space.” Our implementation identifies the known-free side of
  that boundary, groups the cells, and passes reachable representative
  locations to DQN. The simulator supplies frontier geometry. The network
  learns how to score the choices it is offered.
  [Yamauchi, 1997](https://www.cs.cmu.edu/~motionplanning/papers/sbp_papers/integrated1/yamauchi_frontiers.pdf)
- Explore-Bench describes Level-0 as “especially designed for fast DRL
  training.” We reuse its grid-based setting, sensor and A* components, and
  the project's shared Level-0 research workflow. The project's fixed clock
  executes one route edge per decision, and this pilot routes through delivered
  belief. The pilot is a new experiment within that benchmark.
  [Explore-Bench, Sections V and VI](https://arxiv.org/abs/2202.11931)
- Ronneberger et al. describe a “contracting path to capture context” and an
  expanding path for localization. The same design idea provides a vocabulary
  for our encoder, decoder, and skip connections. We use fixed interpolation,
  a separate non-map branch, and a single Q-value per location.
  [U-Net, Section 2](https://arxiv.org/abs/1505.04597)

## Training lesson 1. One trip through the training loop

```mermaid
flowchart LR
    A["Saved map and seeded spawn"] --> B["Session reset and initial sensing"]
    B --> C["Actor observation and legal mask"]
    C --> D["Pick one legal action per robot"]
    D --> E["Route one edge, sense, share, reward"]
    E --> F["Save each robot transition"]
    E --> C
    F --> G["Sample a batch and update online Q"]
    G --> D
```

1. **Start the learner.** [`__main__.py`](../../explore_bench/__main__.py)
   parses the CLI. [`config.py`](../../explore_bench/config.py) loads the experiment
   and checks its settings and map files. The `dqn` key sends
   [`training.train`](../../explore_bench/training.py) to
   [`train_dqn`](../../explore_bench/dqn_training.py). The learner initializes
   its random sources, online network, identical target copy, Adam optimizer,
   float16-backed replay, and run metadata. The online network supplies
   predictions and receives gradient updates. The target copy supplies the
   future-value estimates between refreshes. The first weight export is the
   initialized network at step zero.
2. **Start one two-robot episode.** [`TrainingWorld.reset`](../../explore_bench/worlds.py)
   selects a saved training map and an episode seed. `task_for` reads its
   occupancy grid, chooses distinct free start cells and headings, and records
   the map hash. [`Session.reset_task`](../../explore_bench/session.py) loads
   the same map, senses at both starts, and initializes the communication
   broker and position histories. This sensing happens at step zero before
   a policy action earns any reward. Coverage at reset can already be above
   zero.
3. **Build what each robot sees.** The shared
   [observation builder](../../onpolicy/onpolicy/envs/GridEnv/observations.py)
   creates four private map channels (observed cells, obstacles, self pose,
   and own path history) and four delivered-map channels (known cells,
   obstacles, peer pose and peer freshness). `actor_inputs` puts delivered
   maps first, yielding `[2, 8, 64, 64]` for this one world. It also produces
   `[2, 50]` from 8 patch candidates × 5 features, 8 radio-status values,
   and 2 identity entries. DQN consumes the actor fields. The critic-only
   fields and the two extra frontier helper arrays stay outside the network.
4. **Find and choose a legal goal.** `frontier_candidates` finds known-free
   cells with a north, south, east, or west unknown neighbor. It groups them
   with eight-neighbor connectivity and chooses the real cell closest to each
   group's mean position. `frontier_targets` filters representatives whose
   destination is free and reachable. `frontier_qmap` projects these to
   the 64 × 64 grid. A collision in a Q-map cell keeps the target closest
   to that cell's center, with deterministic ties. A robot with no reachable
   frontier gets one legal action, staying at its current position. The mask
   says which cells are legal. The goal lookup says which exact full-resolution
   cell a legal index means. Both are recomputed when the observation changes.
5. **Move, sense, and get a reward.** [`Session.step_request`](../../explore_bench/session.py)
   receives exact `motion_goals` and communication action zero. It routes
   through the robot's delivered belief using bounded A*, moves at most one
   edge, updates heading when it moves, and senses at the resulting pose.
   The [sensor module](../../onpolicy/onpolicy/envs/GridEnv/sensors.py)
   uses the true map to simulate visibility at that pose. The
   [communication broker](../../onpolicy/onpolicy/envs/GridEnv/communication.py)
   merges what each robot has sensed under perfect sharing. The simulator's
   access to the true map for sensing and coverage is separate from what the
   controller receives for action selection.
6. **Record and continue.** Coverage counts the union of cells sensed by
   either robot, among ground-truth cells whose value differs from the
   unknown/outside value. The reward is 0.02 times newly covered team cells,
   plus 0.10 if coverage reaches 99%, minus each robot's communication cost.
   Perfect sharing produces the same task reward for both robots in this
   pilot. Each robot still gets its own replay row. At reset, the collector
   uses the new episode's observation for its next decision. Replay uses the
   ending observation for the action that earned the reward.

The loop connects these steps in four lines. Each `actor` is the observation
dictionary for the robots in one world. The outer process handles network
inference and stores replay, and `WorldBatch.step` sends requests to four
independent worker processes in the pilot.

```python
actions = collect_actions(online, actors, epsilon, rng, device)
results = worlds.step([request(row, actor) for row, actor in zip(actions, actors)])
steps += len(results)
for actor, row, result in zip(actors, actions, results):
    replay.append_step(actor, row, result)
```

`collect_actions` samples independently for each robot. During warm-up it
chooses uniformly among that robot's legal actions. Later the probability of a
random legal action is epsilon, with the highest-scoring legal action chosen
otherwise. The 4,096-step pilot yields 8,192 robot transitions. With four
worlds, one parent iteration yields four environment steps and eight replay
rows. Warm-up reaches 512 rows after 256 environment steps, or 64 parent
iterations. The first optimizer update runs at step 256. Then the learner
updates every eight environment steps, for 481 updates in a complete pilot.
[Collector and schedule](../../explore_bench/dqn_training.py)

## Training lesson 2. How one saved action changes the weights

A Q-value is an estimate of discounted future reward for taking one action
in the current observation and then following good actions afterward. The
network predicts a value for the action that actually happened. The target
combines the immediate reward with its estimate of the best legal next move.
Reusing older transitions collected under different weights or random actions
is the **off-policy** part of DQN. The behavior that collected a row may
have taken a different next action than the one used in this target.

```python
scores = target(next_maps, next_other).flatten(1)
best = scores.masked_fill(~next_mask.flatten(1), -torch.inf).amax(dim=1)
return rewards + gamma * best.masked_fill(terminated, 0.0)
```

In a hypothetical batch row, suppose the robot earned 0.40 for 20 new team
cells. At the next observation, two legal actions score 1.2 and 2.0, and an
illegal cell scores 50.0. Masking removes the illegal score. With
`gamma = 0.99`, the target is `0.40 + 0.99 × 2.0 = 2.38`. If the learning
reward were 0.50 at a success transition, including the success bonus, the
target would be 0.50 regardless of the next scores.

A 1,000-step cap is a **truncation**, so the target still includes the
future-value estimate from the final observation. Reaching the actual
coverage goal is a **termination**, so the future-value term is zero.
Pardo et al. describe “bootstrapping from the value of the state at the end
of each partial episode” when the time limit is external to the task.
Benchmark scoring still marks an episode that reaches the cap below 99%
as a failure. That scoring rule and the learning target serve different purposes.
[Learning target](../../explore_bench/dqn_training.py) ·
[Pardo et al., 2018](https://proceedings.mlr.press/v80/pardo18a.html)

```python
predicted = online(maps, other).flatten(1).gather(1, actions[:, None]).squeeze(1)
expected = learning_targets(target, next_maps, next_other, mask, rewards, terminated, training["gamma"])
loss = F.smooth_l1_loss(predicted, expected)
```

For a batch of 16 robot transitions the online Q output is `[16, 64, 64]`.
Flattening gives `[16, 4096]` and `gather` takes the previously executed
action from each row. This yields 16 predictions matched to 16 targets.
Smooth L1 loss is quadratic for small errors and linear for large errors.
The trainer backpropagates through the online predictions, clips the
gradient norm at 10, and takes an Adam step at learning rate 0.0001.
The target calculation runs with gradients off. Every 100 optimizer updates,
the learner copies the online weights to the target network.
The same target network supplies the next-action ranking and its value.
[Optimizer and target refresh](../../explore_bench/dqn_training.py) ·
[Mnih et al., training methods](https://web.stanford.edu/class/psych209/Readings/MnihEtAlHassibis15NatureControlDeepRL.pdf)

## Training lesson 3. From weights to a benchmark score

`save_policy` publishes an immutable checkpoint directory with `actor.pt`
and a manifest containing the configuration and weight hashes.
`DQNController` checks those hashes and loads the network once, then runs
greedy legal-action inference without collecting replay or fitting weights.
`evaluation.validate` runs both the initialized and the trained checkpoints
on the same 20 tasks. `scoring.select` ranks them using those validation
outcomes. The winner can be the initialized checkpoint. `evaluate` then
loads the winner and runs the familiar and unseen suites using fixed task
seeds. [Checkpoint loader](../../explore_bench/dqn.py) ·
[Evaluation stages](../../explore_bench/evaluation.py)

[`recording.py`](../../explore_bench/recording.py) saves measured coverage,
motion, and communication by episode, step, and robot. Training records
completed episodes and the learner logs optimizer updates separately.
[`scoring.py`](../../explore_bench/scoring.py) checks artifact hashes and
paired-task identities, then computes metrics such as success rate, final
coverage, coverage area under the curve, and capped time to 99%. Area under
the curve summarizes coverage over the episode horizon, so earlier coverage
helps the score. One training seed yields one policy result per suite and
no across-training-seed confidence interval.

### What we can compare with MAPPO

Both methods solve the same fixed-step task with the same actor observation
fields, sensors, communication, reward and coverage definitions. MAPPO's
actor learns a coordinate policy and its centralized critic estimates state
value during training. The simulator snaps MAPPO's coordinates to viable
frontier goals. DQN predicts per-robot action values with a shared network
and uses legal actions directly. Its target network is a copy of the Q-model.
The actor architecture, action representation, and training recipe also
differ. The comparison measures the complete methods under the common
benchmark settings. A single integration pilot establishes a path from data
collection to scoring. Learning and generalization require controlled
comparisons on repeated seeds and held-out maps.
[Project design decisions](plan.md#decision-log) ·
[Yu et al., MAPPO](https://arxiv.org/abs/2103.01955)
