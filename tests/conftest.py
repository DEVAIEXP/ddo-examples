"""Shared CPU test isolation."""

import sys

import pytest


@pytest.fixture(autouse=True)
def isolate_loaded_custom_blocks():
    """Forget the custom-block modules a test loaded.

    Every local custom-block set (LTX, MiniMax-H3, Qwen) loads under the same `diffusers_modules.local` package,
    so a module left in `sys.modules` by one test would be returned instead of another set's module of the same name.
    """
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name == "diffusers_modules" or name.startswith("diffusers_modules."):
            sys.modules.pop(name, None)
