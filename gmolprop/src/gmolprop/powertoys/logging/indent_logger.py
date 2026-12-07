"""IndentLogger adds indentation to log messages."""

import logging
from typing import Self

# https://stackoverflow.com/questions/58592557/how-to-wrap-python-logging-module


class IndentLogger(logging.Logger):
    """Wraps a logger while adding indentation to log messages."""

    def __init__(
        self, logger: logging.Logger, indent_level: int = 0, indent_str: str = '  '
    ) -> None:
        """Initialize class by a logger and an optional indent level and character."""
        self.__class__ = type(
            logger.__class__.__name__, (self.__class__, logger.__class__), {}
        )
        self.__dict__ = logger.__dict__

        self.logger = logger
        self.indent_level = indent_level
        self.indent_str = indent_str

    def increase(self) -> None:
        """Increase indentation level."""
        self.indent_level += 1

    def decrease(self) -> None:
        """Decrease indentation level."""
        self.indent_level -= 1

    def __enter__(self) -> Self:
        """Enter class by 'with' keyword."""
        self.increase()
        return self

    def __exit__(self, exception_type, exception_value, exception_traceback) -> None:  # noqa: ANN001
        """Exit class by 'with' keyword."""
        self.decrease()

    def _log(
        self,
        level,
        msg,
        args,
        exc_info=None,
        extra=None,
        stack_info=False,  # noqa: ANN001, ANN202, FBT002, PLR0913
        stacklevel=2,
    ) -> None:  # noqa: ANN001
        if False:
            import inspect

            # https://stackoverflow.com/questions/5498907/show-log-context-level-by-indentation-or-prefix-length
            outer_frames = inspect.getouterframes(inspect.currentframe())
            _frame, _filename, _line_number, _function_name, lines, _index = (
                outer_frames[4]
            )
            line = lines[0]
            indentation_level = line.find(line.lstrip())
        else:
            indentation_level = self.indent_level

        msg = indentation_level * self.indent_str + msg
        self.logger._log(level, msg, args, exc_info, extra, stack_info, stacklevel)  # noqa: SLF001
