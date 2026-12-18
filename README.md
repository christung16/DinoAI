# DinoAI

Train a Deep Q-Network (DQN) to play Chromium's dinosaur game using pixel observations, PyTorch, and Stable-Baselines3.

The current environment runs the game in a dedicated Playwright-controlled Chromium browser. It advances a fixed number of simulation frames per action, so the game does not continue moving while the model is learning.

## Features

- Gymnasium environment with jump, duck, and run actions.
- Direct canvas capture instead of desktop screenshots or mouse calibration.
- Four-frame observations to provide motion information.
- Crash detection and reset verification using the game's state.
- TensorBoard logging of episode reward, game score, and simulated survival time.
- Separate checkpoint directories for each training run.
- Headed or headless execution and deterministic policy evaluation.

## Project files

| File | Purpose |
| --- | --- |
| [DinoAI.ipynb](./DinoAI.ipynb) | Main setup, environment checks, training, and evaluation workflow. |
| [dino_env.py](./dino_env.py) | Fixed-step browser environment and frame-stacking wrapper. |
| [requirements.txt](./requirements.txt) | Python dependencies and compatibility constraints. |

## Setup

You need Python with `venv` support and VS Code with the Python and Jupyter extensions. Use a Python version for which the dependencies in the requirements file are available.

The following terminal commands use macOS/Linux paths:

```bash
git clone https://github.com/christung16/DinoAI.git
cd DinoAI

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m playwright install chromium
```

Skip virtual-environment creation if you already have the project's `.venv`. On Windows, use `.venv\Scripts\python.exe` instead of `.venv/bin/python`.

The Chromium download is a separate step: installing the Playwright Python package does not install its browser binary.

Open [DinoAI.ipynb](./DinoAI.ipynb) in VS Code and select the project's `.venv` as the notebook kernel. Restart the kernel after changing dependencies or the environment module.

### Dependency constraints

- Playwright is pinned because the environment uses the bundled Chromium game's internal `Runner` API.
- `setuptools<81` retains `pkg_resources`, required by the TensorBoard version used during development.
- The notebook baseline uses the CPU and does not require CUDA.

## Run the notebook

Run cells in order, rather than starting with the training or evaluation cell.

### 1. Check the environment

The notebook creates a browser, verifies simulation timing, previews observations, checks crash/reset behavior, and runs a random-policy reference.

```python
HEADLESS = False
```

Use `False` to watch Chromium, or `True` to run without a visible window.

**Do not manually press Space, reload, navigate, resize, or play in the controlled browser.** The notebook starts and advances the game itself. A frozen display between actions is intentional.

### 2. Train a fresh DQN

The training section builds a monitored, four-frame environment and a new `DQN("CnnPolicy", ...)` model.

| Setting | Value |
| --- | --- |
| Replay buffer | 10,000 transitions |
| Learning starts | 5,000 steps |
| Learning rate | `1e-4` |
| Batch size | 32 |
| Training frequency | Every 4 environment steps |
| Gradient steps | 1 per training update |
| Target update interval | 2,000 steps |
| Exploration decay | First 40% of the requested training steps |
| Final exploration probability | 0.05 |
| Seed | 42 |
| Device | CPU |

Set the experiment length through `model.learn(total_timesteps=...)`. More steps do not guarantee convergence; compare evaluation scores across runs.

The replay buffer's observation arrays require approximately **1.6 GB**, in addition to the model, browser, and training tensors. Reduce `buffer_size` if memory is limited.

Training writes:

```text
logs/
  DQN_fixedstep_<run>/
train/
  dqn_fixedstep/
    <timestamp>/
      checkpoint_10000.zip
      checkpoint_20000.zip
      ...
      final_model.zip
```

Checkpoints are saved every 10,000 steps. They are periodic snapshots, not automatically selected best models. The final model is saved after training completes successfully.

### 3. Evaluate

The evaluation section loads the new final model, creates the same frame-stacking wrapper, and uses `deterministic=True` on held-out episode seeds.

It reports each episode's actual game score and simulated survival time, followed by their means. Adjust `range(...)` in the evaluation cell to choose the number of episodes.

Evaluation is paced at approximately normal speed: one four-frame action every `4 / 60` seconds, accounting for prediction and browser processing time. Slower hardware can make playback slower than real time. Training intentionally runs without this pacing.

To evaluate a saved run in a new kernel, set `CHECKPOINT_DIR` to that run's timestamped directory before loading `final_model.zip`.

**Older checkpoints from the desktop-capture pipeline are incompatible with the new observation shape.** Train a new model rather than loading an old `best_model_*.zip`.

## How observations and timing work

The browser displays the entire **600 x 150** game canvas. The agent does not observe the desktop, browser controls, or DevTools.

The observation pipeline:

1. Reads pixels directly from the game canvas.
2. Crops the left **420 x 150** pixels, retaining the dinosaur and approaching terrain.
3. Converts to grayscale and resizes to **235 x 84**.
4. Adds five horizontal border pixels, producing a single-frame shape of `(1, 84, 240)`.
5. Stacks four observations, producing a model input shape of `(4, 84, 240)`.

| Action | Behavior |
| --- | --- |
| `0` | Jump or continue holding jump. |
| `1` | Duck on the ground or speed-drop while airborne. |
| `2` | Run without jumping or ducking. |

Each action advances up to **four simulation frames at 60 Hz**, stopping early on a crash. A full step represents about **0.0667 simulated seconds**. Wall-clock pauses do not advance the game.

Reward is the number of frames advanced divided by four: normally `1`, or a fraction when a crash ends the step early. It measures simulated survival, **not the displayed score**.

## TensorBoard

From the project directory:

```bash
.venv/bin/python -m tensorboard.main --logdir ./logs --host 127.0.0.1 --port 6006
```

Open [http://127.0.0.1:6006](http://127.0.0.1:6006) and select a `DQN_fixedstep_*` run. Stop the server with `Ctrl+C` in its terminal.

Useful metrics:

- `rollout/score_mean`: mean game score over recent training episodes.
- `rollout/survival_seconds_mean`: mean simulated episode duration.
- `rollout/ep_rew_mean`: mean accumulated survival reward.
- `rollout/exploration_rate`: probability of selecting a random training action.
- `train/loss`: DQN optimization loss; a low value alone does not establish a good policy.

Training metrics include exploratory actions. Use deterministic evaluation to judge the trained policy, and do not compare reward curves directly with runs from the old environment.

## Troubleshooting

### Chromium cannot launch

Run the browser-install command using the same environment as the notebook kernel:

```bash
.venv/bin/python -m playwright install chromium
```

### TensorBoard repeatedly asks to install, or cannot find `pkg_resources`

The VS Code launcher may be using a different Python interpreter. Use the explicit project-environment command above. If dependencies have changed, reinstall from the requirements file and restart the notebook kernel.

### Reset reports an undefined controller or `horizon` error

Reloading or navigating the controlled page can remove the injected controller. Recreate the environment using the notebook's **Create Environment** section. Restart the kernel first if the environment module was edited.

### The browser shows only a narrow part of the game

The adapter explicitly expands the game container without the usual intro animation. If using an older loaded module, restart the kernel and recreate the environment. The full-canvas preview and cropped model observation are intentionally different.

### Reward is not improving

First run the timing and crash/reset checks. Then inspect deterministic evaluation scores, exploration, observation quality, and multiple training seeds. A fixed training budget, including 100,000 steps, is not a guarantee of learning.

## Publishing to GitHub

Publish [DinoAI.ipynb](./DinoAI.ipynb) alongside [dino_env.py](./dino_env.py), [requirements.txt](./requirements.txt), and this README.

The current [.gitignore](./.gitignore) excludes alternate `DinoAI_complete*` copies, virtual environments, generated logs, model checkpoints, Python caches, tests, and PowerPoint files. These remain local unless you intentionally change the ignore rules.

Review notebook outputs before publishing. Keep the virtual environment, generated training logs, and model checkpoints out of regular source commits unless you intentionally want to distribute them.
