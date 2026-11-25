"""Host-side step observation for Modular loop blocks without a step callback.

Some official Modular denoise loops (for example Stable Diffusion XL) report
progress only through ``progress_bar``. Shadowing that method on one loop block
instance records the same asynchronous host intervals as a step callback,
without changing block code or global state. Observe the instance before
``init_pipeline``: the pipeline runs the instance it is given, while its public
``blocks`` property returns a copy.
"""


class StepProgress:
    """Forward a progress bar and call ``on_step`` after each update."""

    def __init__(self, bar, on_step):
        self.bar, self.on_step = bar, on_step

    def __enter__(self):
        self.bar.__enter__()
        return self

    def __exit__(self, *exc):
        return self.bar.__exit__(*exc)

    def update(self, n=1):
        self.bar.update(n)
        self.on_step()


def observe_denoise_steps(loop_block, on_step):
    """Shadow ``progress_bar`` on this loop block instance only and return it."""
    original = loop_block.progress_bar

    def progress_bar(iterable=None, total=None):
        return StepProgress(original(iterable=iterable, total=total), on_step)

    loop_block.progress_bar = progress_bar
    return loop_block
