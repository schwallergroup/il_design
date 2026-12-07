"""Decorator to log function enter and leave.

https://stackoverflow.com/a/71407216
https://code.likeagirl.io/testing-in-python-pytest-and-decorators-53ff8e564cd9
"""

from __future__ import annotations

import logging
from functools import wraps
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable


def log(
    name_index: int | None = None,
    logger: logging.Logger | None = None,
    log_level: logging.Level = logging.DEBUG,
) -> any:
    if logger is None:
        logger = logging.getLogger()

    def log_msg(msg, *args) -> None:
        logger.log(log_level, msg, *args, stacklevel=4)

    def decor(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            name = f'({args[name_index]})' if name_index is not None else ''
            with logger:
                log_msg('ENTER %s %s ...', func.__name__, name)
                result = func(*args, **kwargs)
                log_msg('LEAVE %s %s.', func.__name__, name)
            return result

        return wrapper

    return decor
