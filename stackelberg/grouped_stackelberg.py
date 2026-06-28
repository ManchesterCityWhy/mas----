"""Compatibility entry point for the grouped CEM Stackelberg experiment.

The implementation was renamed to :mod:`stackelberg.grouped_cem_stackelberg`
after the README and deep RL module had already standardized on
``stackelberg.grouped_stackelberg``. Keeping this shim makes both command forms
and imports reproducible.
"""

from .grouped_cem_stackelberg import *  # noqa: F401,F403
from .grouped_cem_stackelberg import main


if __name__ == "__main__":
    main()
