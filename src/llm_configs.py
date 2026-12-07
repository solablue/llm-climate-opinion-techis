"""
LLM Configuration Module
Centralized configuration for all LLM providers and models
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
import yaml
import logging

logger = logging.getLogger(__name__)


class LLMProvider(Enum):
    """Available LLM providers"""
    OLLAMA = "ollama"
    OPENAI = "openai"


@dataclass
class LLMConfig:
    """Configuration for LLM providers"""
    provider: LLMProvider
    model: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    temperature: float = 0.0
    max_tokens: int = 10
    top_p: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return {
            "provider": self.provider.value,
            "model": self.model,
            "api_key": self.api_key,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'LLMConfig':
        """Create config from dictionary"""
        return cls(
            provider=LLMProvider(data["provider"]),
            model=data["model"],
            api_key=data.get("api_key"),
            base_url=data.get("base_url"),
            temperature=data.get("temperature", 0.0),
            max_tokens=data.get("max_tokens", 10),
            top_p=data.get("top_p")
        )


def load_api_keys(file_path: str = "api_keys.yaml") -> Dict[str, Any]:
    """Load API keys from configuration file"""
    try:
        with open(file_path, 'r') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        logger.warning(f"API keys file not found: {file_path}")
        return {}
    except Exception as e:
        logger.error(f"Error loading API keys: {e}")
        return {}


class LLMConfigManager:
    """Manages LLM configurations and presets"""
    
    def __init__(self, api_keys_file: str = "api_keys.yaml", models_config_file: str = "config/llm_models.yaml"):
        """Initialize with API keys and models configuration files"""
        self.api_keys = load_api_keys(api_keys_file)
        self.models_config = self._load_models_config(models_config_file)
        self.presets = self._initialize_presets_from_config()
    
    def _load_models_config(self, file_path: str) -> Dict[str, Any]:
        """Load models configuration from YAML file"""
        try:
            with open(file_path, 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            logger.warning(f"Models config file not found: {file_path}, using defaults")
            return self._get_default_models_config()
        except Exception as e:
            logger.error(f"Error loading models config: {e}, using defaults")
            return self._get_default_models_config()
    
    def _get_default_models_config(self) -> Dict[str, Any]:
        """Get default models configuration if YAML file is not available"""
        return {
            "defaults": {"temperature": 0.0, "max_tokens": 10},
            "models": {
                "ollama": [
                    {"name": "llama3", "temperature": 0.0, "max_tokens": 10},
                    {"name": "gemma3", "temperature": 0.0, "max_tokens": 10},
                    {"name": "phi4", "temperature": 0.0, "max_tokens": 10},
                    {"name": "mistral", "temperature": 0.0, "max_tokens": 10}
                ],
                "openai": [
                    {"name": "gpt-4o-2024-08-06", "temperature": 0.0, "max_tokens": 10},
                    {"name": "gpt-5-2025-08-07", "temperature": 1.0, "max_tokens": 1000}
                ]
            },
            "presets": {
                "local": [{"provider": "ollama", "model": "llama3"}],
                "fast": [{"provider": "ollama", "model": "phi4"}]
            }
        }
    
    def _initialize_presets_from_config(self) -> Dict[str, List[LLMConfig]]:
        """Initialize presets from configuration file"""
        presets = {}
        
        # Load presets from config
        config_presets = self.models_config.get("presets", {})
        for preset_name, preset_configs in config_presets.items():
            preset_llm_configs = []
            for config_item in preset_configs:
                try:
                    llm_config = self._create_config_from_preset(config_item)
                    if llm_config:
                        preset_llm_configs.append(llm_config)
                except Exception as e:
                    logger.warning(f"Failed to create config for {config_item}: {e}")
            
            if preset_llm_configs:
                presets[preset_name] = preset_llm_configs
        
        # Add fallback presets if not in config
        if "local" not in presets:
            presets["local"] = self.get_local_configs()
        
        return presets
    
    def _create_config_from_preset(self, config_item: Dict[str, Any]) -> Optional[LLMConfig]:
        """Create LLMConfig from preset configuration item"""
        provider_str = config_item.get("provider")
        model_name = config_item.get("model")
        
        if not provider_str or not model_name:
            return None
        
        try:
            provider_enum = LLMProvider(provider_str)
        except ValueError:
            logger.warning(f"Unknown provider: {provider_str}")
            return None
        
        # Get model details from models config
        model_details = self._get_model_details(provider_str, model_name)
        
        # Use temperature from preset config or model details or defaults
        temperature = config_item.get("temperature") or model_details.get("temperature") or self.models_config.get("defaults", {}).get("temperature", 0.0)
        max_tokens = config_item.get("max_tokens") or model_details.get("max_tokens") or self.models_config.get("defaults", {}).get("max_tokens", 10)
        
        # Get API key and base URL
        api_key = None
        base_url = None

        if provider_str == "ollama":
            base_url = self.api_keys.get('ollama', {}).get('base_url', 'http://localhost:11434')
        else:
            api_key = self.api_keys.get(provider_str, {}).get('api_key')
            if not api_key:
                logger.warning(f"No API key found for {provider_str}")
                return None

        return LLMConfig(
            provider=provider_enum,
            model=model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens
        )
    
    def _get_model_details(self, provider: str, model_name: str) -> Dict[str, Any]:
        """Get model details from configuration"""
        models = self.models_config.get("models", {}).get(provider, [])
        for model in models:
            if model.get("name") == model_name:
                return model
        return {}
    
    def get_experiment_config(self, experiment_name: str) -> Optional[Dict[str, Any]]:
        """Get experiment configuration by name"""
        experiments = self.models_config.get("experiments", {})
        return experiments.get(experiment_name)

    def get_local_configs(self) -> List[LLMConfig]:
        """Get configurations for local Ollama models"""
        base_url = self.api_keys.get('ollama', {}).get('base_url', 'http://localhost:11434')
        return [
            LLMConfig(LLMProvider.OLLAMA, "llama3", base_url=base_url, temperature=0.0),
            LLMConfig(LLMProvider.OLLAMA, "gemma3", base_url=base_url, temperature=0.0),
            LLMConfig(LLMProvider.OLLAMA, "phi4", base_url=base_url, temperature=0.0),
            LLMConfig(LLMProvider.OLLAMA, "mistral", base_url=base_url, temperature=0.0),
        ]
    
    def get_openai_configs(self) -> List[LLMConfig]:
        """Get configurations for OpenAI models"""
        api_key = self.api_keys.get('openai', {}).get('api_key')
        if not api_key:
            logger.warning("OpenAI API key not found in api_keys.yaml")
            return []

        return [
            LLMConfig(LLMProvider.OPENAI, "gpt-4o-2024-08-06", api_key=api_key, temperature=0.0),
            LLMConfig(LLMProvider.OPENAI, "gpt-5-2025-08-07", api_key=api_key, temperature=1.0, max_tokens=1000),
        ]
    
    def get_fast_configs(self) -> List[LLMConfig]:
        """Get fast/cheap model configurations for quick testing"""
        configs = []

        # Add local models (fastest)
        base_url = self.api_keys.get('ollama', {}).get('base_url', 'http://localhost:11434')
        configs.append(LLMConfig(LLMProvider.OLLAMA, "phi4", base_url=base_url, temperature=0.0))

        # Add fast cloud models if API keys available
        if self.api_keys.get('openai', {}).get('api_key'):
            configs.append(LLMConfig(
                LLMProvider.OPENAI, "gpt-4o-2024-08-06",
                api_key=self.api_keys['openai']['api_key'],
                temperature=0.0
            ))

        return configs
    
    def get_accurate_configs(self) -> List[LLMConfig]:
        """Get high-accuracy model configurations"""
        configs = []

        # Add high-quality models if API keys available
        if self.api_keys.get('openai', {}).get('api_key'):
            configs.append(LLMConfig(
                LLMProvider.OPENAI, "gpt-4o-2024-08-06",
                api_key=self.api_keys['openai']['api_key'],
                temperature=0.0
            ))

        # Add local models as fallback
        base_url = self.api_keys.get('ollama', {}).get('base_url', 'http://localhost:11434')
        configs.append(LLMConfig(LLMProvider.OLLAMA, "llama3", base_url=base_url, temperature=0.0))

        return configs
    
    def get_comprehensive_configs(self) -> List[LLMConfig]:
        """Get a comprehensive set of models for comparison"""
        configs = []

        # Add one model from each provider
        base_url = self.api_keys.get('ollama', {}).get('base_url', 'http://localhost:11434')
        configs.append(LLMConfig(LLMProvider.OLLAMA, "llama3", base_url=base_url, temperature=0.0))

        if self.api_keys.get('openai', {}).get('api_key'):
            configs.append(LLMConfig(
                LLMProvider.OPENAI, "gpt-4o-2024-08-06",
                api_key=self.api_keys['openai']['api_key'],
                temperature=0.0
            ))

        return configs
    
    def get_preset(self, preset_name: str) -> List[LLMConfig]:
        """Get a preset configuration by name"""
        if preset_name not in self.presets:
            raise ValueError(f"Unknown preset: {preset_name}. Available: {list(self.presets.keys())}")
        return self.presets[preset_name]
    
    def create_custom_config(
        self,
        provider: str,
        model: str,
        temperature: float = None,
        max_tokens: int = None,
        top_p: float = None,
        use_api_key: bool = True,
        ollama_host: str = None
    ) -> LLMConfig:
        """Create a custom LLM configuration

        If temperature or max_tokens are not provided, they will be looked up from the YAML config.
        If not found in YAML, defaults will be used (temperature=0.0, max_tokens=10).
        """
        provider_enum = LLMProvider(provider)

        # Look up model config from YAML if temperature or max_tokens not provided
        if temperature is None or max_tokens is None:
            models_in_provider = self.models_config.get("models", {}).get(provider, [])
            model_config = None
            for m in models_in_provider:
                if m.get("name") == model:
                    model_config = m
                    break

            if model_config:
                if temperature is None:
                    temperature = model_config.get("temperature", self.models_config.get("defaults", {}).get("temperature", 0.0))
                if max_tokens is None:
                    max_tokens = model_config.get("max_tokens", self.models_config.get("defaults", {}).get("max_tokens", 10))
            else:
                # Fallback to defaults
                if temperature is None:
                    temperature = self.models_config.get("defaults", {}).get("temperature", 0.0)
                if max_tokens is None:
                    max_tokens = self.models_config.get("defaults", {}).get("max_tokens", 10)

        # Get API key if needed
        api_key = None
        base_url = None

        if use_api_key and provider != "ollama":
            api_key = self.api_keys.get(provider, {}).get('api_key')
            if not api_key:
                logger.warning(f"No API key found for {provider}")

        if provider == "ollama":
            # Use provided ollama_host or fall back to config or default
            base_url = ollama_host or self.api_keys.get('ollama', {}).get('base_url', 'http://localhost:11434')

        return LLMConfig(
            provider=provider_enum,
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p
        )
    
    def list_available_models(self) -> Dict[str, List[Dict[str, Any]]]:
        """List all available models by provider with details"""
        available = {}
        
        models_config = self.models_config.get("models", {})
        
        for provider, models in models_config.items():
            # For ollama, always include (no API key needed)
            if provider == "ollama":
                available[provider] = models
            # For cloud providers, only include if API key is present
            elif self.api_keys.get(provider, {}).get('api_key'):
                available[provider] = models
        
        return available
    
    def list_available_model_names(self) -> Dict[str, List[str]]:
        """List just the model names by provider (simplified version)"""
        available = {}
        models_with_details = self.list_available_models()
        
        for provider, models in models_with_details.items():
            available[provider] = [model["name"] for model in models if "name" in model]
        
        return available