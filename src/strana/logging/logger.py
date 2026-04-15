from collections.abc import Iterable, Callable
from typing import Any, TypeVar
import logging
import time

from rich.logging import RichHandler
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.progress import track
from rich.traceback import install

install()
T = TypeVar("T")

class Logger:
    def __init__(self, name: str = __name__, level: int = logging.INFO) -> None:
        logging.basicConfig(
            level=level,
            format="%(message)s",
            datefmt="[%X]",
            handlers=[RichHandler(markup=True, rich_tracebacks=True)],
        )
        self._logger = logging.getLogger(name)
        self._stacklevel = 3

    def logdebug(self, message: str = "") -> None:
        self._logger.debug(message, stacklevel=self._stacklevel)

    def loginfo(self, message: str = "") -> None:
        self._logger.info(message, stacklevel=self._stacklevel)

    def logwarning(self, message: str = "") -> None:
        self._logger.warning(message, stacklevel=self._stacklevel)

    def logerror(self, message: str = "") -> None:
        self._logger.error(message, stacklevel=self._stacklevel)

    def logcritical(self, message: str = "") -> None:
        self._logger.critical(message, stacklevel=self._stacklevel)

    def logprocess(self, task_description: str = "Anonymous Process") -> Callable[[Callable[..., T]], Callable[..., T]]:
        """
        Context manager to log started and elapsed time of a task.
        """

        def decorator(fn: Callable[..., T]) -> Callable[..., T]:
            def wrapper(*args: Any, **kwargs: Any) -> T:
                with Progress(
                    SpinnerColumn(),
                    TimeElapsedColumn(),
                    TextColumn(f"[progress.description]{task_description}"),
                    transient=True,
                ) as progress:
                    progress.add_task(description=task_description, total=None)
                    self.loginfo(f"[bold]{task_description}[/bold] started.")
                    tic = time.perf_counter()
                    result = fn(*args, **kwargs)
                    toc = time.perf_counter()
                    self.loginfo(
                        f"[bold]{task_description}[/bold] finished in {(toc - tic):.4f} secs."
                    )
                return result

            return wrapper

        return decorator

    def tic(self) -> None:
        pass

    def toc(self) -> None:
        pass

    def progressbar(self, *args, **kwargs) -> Iterable:
        return track(*args, **kwargs)
