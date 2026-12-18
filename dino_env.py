"""Fixed-step Chromium Dino environment for the training notebook."""

import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import cv2
import numpy as np
from gymnasium import Env
from gymnasium.error import ResetNeeded
from gymnasium.spaces import Box, Discrete
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright


_INITIALIZE = """
() => {
    const r = Runner.getInstance();
    for (const name of ['update', 'restart', 'gameOver', 'scheduleNextUpdate']) {
        if (typeof r[name] !== 'function') {
            throw new Error(`Unsupported Chromium Dino API: ${name}`);
        }
    }
    cancelAnimationFrame(r.raqId);
    r.raqId = 0;
    r.scheduleNextUpdate = () => {};
    r.onVisibilityChange = () => {};
    window.dinoClock = 1000;
    performance.now = () => window.dinoClock;
    // We skip the normal intro animation that expands the container from 44px.
    r.containerEl.style.width = `${r.dimensions.width}px`;
    r.activated = true;
    r.gameOver();
    window.dino = r;
}
"""

_RESET = """
(seed) => {
    const r = window.dino;
    let state = seed >>> 0;
    Math.random = () => {
        state = (state + 0x6D2B79F5) >>> 0;
        let value = Math.imul(state ^ (state >>> 15), 1 | state);
        value ^= value + Math.imul(value ^ (value >>> 7), 61 | value);
        return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
    };
    r.horizon.clouds = [];
    r.horizon.addCloud();
    r.raqId = 0;
    r.restart();
    if (r.crashed || !r.playing || r.distanceRan !== 0 || r.runningTime !== 0) {
        throw new Error('Dino reset failed: game is not at a live episode start');
    }
}
"""

_STEP = """
({action, frames}) => {
    const r = window.dino;
    if (r.crashed || !r.playing) {
        throw new Error('Dino is not running; reset before stepping');
    }
    const trex = r.tRex;
    if (action === 1) {
        if (trex.jumping) trex.setSpeedDrop();
        else trex.setDuck(true);
    } else {
        trex.speedDrop = false;
        trex.setDuck(false);
    }
    if (action !== 0) trex.endJump();
    if (action === 0 && !trex.jumping) trex.startJump(r.currentSpeed);
    let advanced = 0;
    for (; advanced < frames && !r.crashed; advanced++) {
        window.dinoClock += 1000 / 60;
        r.update();
    }
    return advanced;
}
"""

_CAPTURE = """
() => {
    const r = window.dino;
    return {
        image: r.canvas.toDataURL('image/png').split(',')[1],
        crashed: r.crashed,
        score: r.distanceMeter.getActualDistance(Math.ceil(r.distanceRan)),
        survival_seconds: r.runningTime / 1000
    };
}
"""


class WebGame(Env):
    """Three actions: jump, duck/speed-drop, and run; four game frames per step."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 15}

    def __init__(self, *, headless: bool = False):
        super().__init__()
        self.observation_space = Box(0, 255, shape=(1, 84, 240), dtype=np.uint8)
        self.action_space = Discrete(3)
        self.render_mode = "rgb_array"
        self._closed = False
        self._needs_reset = True
        # Playwright's sync API must run outside Jupyter's asyncio thread.
        self._executor = ThreadPoolExecutor(max_workers=1)
        try:
            self._executor.submit(self._start_browser, headless).result()
        except BaseException:
            self._executor.shutdown(wait=True)
            self._closed = True
            raise

    def _start_browser(self, headless: bool) -> None:
        with ExitStack() as resources:
            playwright = resources.enter_context(sync_playwright())
            browser = playwright.chromium.launch(headless=headless, channel="chromium")
            resources.callback(browser.close)
            self._page = browser.new_page(
                viewport={"width": 1280, "height": 720}, device_scale_factor=1
            )
            try:
                self._page.goto("chrome://dino")
            except PlaywrightError as error:
                # chrome://dino intentionally renders Chromium's offline error page.
                if "net::ERR_INTERNET_DISCONNECTED" not in str(error):
                    raise
            self._page.wait_for_function(
                "typeof Runner !== 'undefined' && "
                "typeof Runner.getInstance === 'function' && "
                "!!Runner.getInstance().horizon"
            )
            self._page.evaluate(_INITIALIZE)
            self._resources = resources.pop_all()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("The Dino environment is closed; create a new WebGame.")

    def _capture(self) -> tuple[np.ndarray, bool, dict]:
        state = self._page.evaluate(_CAPTURE)
        encoded = np.frombuffer(base64.b64decode(state["image"]), dtype=np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("Chromium returned an invalid Dino canvas image.")
        if frame.shape[:2] != (150, 600):
            raise RuntimeError(f"Unexpected Dino canvas size: {frame.shape[:2]}")
        return frame, state["crashed"], {
            "score": state["score"],
            "survival_seconds": state["survival_seconds"],
        }

    @staticmethod
    def _observation(frame: np.ndarray) -> np.ndarray:
        # Keep the dinosaur and 420px of approaching terrain; omit distant scenery.
        gray = cv2.cvtColor(frame[:, :420], cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (235, 84), interpolation=cv2.INTER_AREA)
        padded = cv2.copyMakeBorder(
            resized, 0, 0, 2, 3, cv2.BORDER_REPLICATE
        )
        return padded[np.newaxis, :, :]

    def _reset_browser(self, seed: int) -> tuple[np.ndarray, dict]:
        self._page.evaluate(_RESET, seed)
        frame, crashed, info = self._capture()
        if crashed:
            raise RuntimeError("Dino crashed during reset.")
        self._last_frame = frame
        return self._observation(frame), info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._ensure_open()
        self._needs_reset = True
        browser_seed = int(self.np_random.integers(0, 2**32))
        observation, info = self._executor.submit(
            self._reset_browser, browser_seed
        ).result()
        self._needs_reset = False
        return observation, info

    def _step_browser(self, action: int):
        advanced = self._page.evaluate(_STEP, {"action": action, "frames": 4})
        frame, crashed, info = self._capture()
        self._last_frame = frame
        return self._observation(frame), advanced / 4.0, crashed, False, info

    def step(self, action):
        self._ensure_open()
        if self._needs_reset:
            raise ResetNeeded("Call reset() before stepping a new Dino episode.")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid Dino action: {action!r}")
        # If browser communication fails, do not allow further steps without reset.
        self._needs_reset = True
        result = self._executor.submit(self._step_browser, int(action)).result()
        self._needs_reset = result[2] or result[3]
        return result

    def render(self):
        self._ensure_open()
        if not hasattr(self, "_last_frame"):
            raise ResetNeeded("Call reset() before rendering Dino.")
        return cv2.cvtColor(self._last_frame, cv2.COLOR_BGR2RGB)

    def close(self):
        if not self._closed:
            try:
                self._executor.submit(self._resources.close).result()
            finally:
                self._closed = True
                self._executor.shutdown(wait=True)


def make_training_env(*, headless: bool = False):
    """Create the same monitored four-frame input for training and evaluation."""
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

    env = DummyVecEnv([
        lambda: Monitor(
            WebGame(headless=headless),
            info_keywords=("score", "survival_seconds"),
        )
    ])
    return VecFrameStack(env, n_stack=4, channels_order="first")
