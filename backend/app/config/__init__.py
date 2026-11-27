"""Configuration package for Tamil Voice AI."""

from .prompt_loader import PromptManager, get_prompt_manager
from .settings import Settings, get_settings

__all__ = ["Settings", "get_settings", "PromptManager", "get_prompt_manager"]
