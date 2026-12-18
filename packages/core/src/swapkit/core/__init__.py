"""core: what every swapkit package shares.

- `Config`: settings loaded from TOML, YAML or JSON, with environment overrides.
- `Registry`: picks a backend by name, so changing one line of config swaps it.
- `LLM`: the smallest possible text-in, text-out interface, used by memory
  consolidation, LLM-as-judge evals and agents.
- `Vault`: secrets in one private file, kept out of logs, saved text and child processes.
"""

from swapkit.core.config import Config, load_config
from swapkit.core.llm import LLM, llms
from swapkit.core.registry import BackendInfo, Registry, RegistryError
from swapkit.core.vault import Vault

__all__ = [
    "LLM",
    "BackendInfo",
    "Config",
    "Registry",
    "RegistryError",
    "Vault",
    "llms",
    "load_config",
]
__version__ = "0.3.0"
