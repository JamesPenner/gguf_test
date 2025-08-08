"""
gguf_framework.py - Main GGUF Framework Entry Point (FIXED)

Part of the GGUF Framework project.
Implements the main user-facing API following the tiered profiling and preset-driven architecture.

Key Features:
- Simple chat() API for all interactions
- Intelligent preset-driven model selection
- Automatic fallback to best available model
- Support for custom models and presets
- RAG system integration ready
- Robust error handling and graceful degradation

FIXES APPLIED:
- Fixed GGUFResponse constructor calls to match new signature
- Corrected parameter handling for model generation
- Fixed error response creation
- Improved response object handling from model loader
- Added proper response time tracking
- Fixed metadata handling

Author: GGUF Framework Project
Version: 1.0.1 (FIXED)
"""

import logging
import os
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field
from datetime import datetime

import sys
sys.path.insert(0, "O:/SPPE/Analytics/Scripts")
import setup_paths

# Project imports
from llm.gguf.gguf_types import GGUFResponse, ModelInfo, ProfilerResult, PresetConfig, PresetType, ErrorStrategy
from llm.gguf.exceptions import GGUFModelLoadError, ConfigurationError, handle_error
from llm.gguf.unified_discovery import UnifiedDiscovery
from llm.gguf.model_loader import ModelLoader
from llm.gguf.utils import validate_json_file, ensure_directory_exists

logger = logging.getLogger(__name__)


@dataclass
class FrameworkState:
    """Current state of the GGUF Framework."""
    current_model: Optional[ModelInfo] = None
    current_preset: Optional[PresetConfig] = None
    available_models: List[ModelInfo] = field(default_factory=list)
    available_presets: List[str] = field(default_factory=list)
    model_profiles: Dict[str, Dict] = field(default_factory=dict)
    is_ready: bool = False
    initialization_time: Optional[float] = None
    last_error: Optional[str] = None


class GGUFFramework:
    """
    Main GGUF Framework - Simple API for intelligent model interactions.
    
    This class provides the primary user interface for the GGUF Framework,
    implementing preset-driven model selection and intelligent optimization.
    
    Features:
    - Simple chat() method handles all interactions
    - Automatic model selection based on profiles and presets
    - Fallback to default models when profiles unavailable
    - Support for custom models and presets
    - RAG system integration ready
    
    Example:
        # Basic usage (auto-selects best model)
        >>> framework = GGUFFramework()
        >>> response = framework.chat("Hello, how are you?")
        >>> print(response.content)
        
        # With specific preset
        >>> framework = GGUFFramework(preset="code_generation")
        >>> response = framework.chat("Write a Python function to calculate fibonacci")
        
        # With specific model
        >>> framework = GGUFFramework(model_path="/path/to/model.gguf")
        >>> response = framework.chat("Analyze this text...")
        
        # RAG usage (future)
        >>> framework = GGUFFramework(preset="rag_qa", rag_source="documents/")
        >>> response = framework.chat("What does the document say about...?")
    """
   
    def __init__(self, 
                model_path: Optional[str] = None,
                preset: str = "general_chat",
                config: Optional[Dict[str, Any]] = None,
                error_strategy: ErrorStrategy = ErrorStrategy.GRACEFUL,
                rag_source: Optional[str] = None,
                auto_load_model: bool = True,        # NEW PARAMETER
                enable_profiling: bool = False):     # NEW PARAMETER
        """
        Initialize the GGUF Framework.
        
        Args:
            model_path: Specific model to use (overrides preset selection)
            preset: Task preset to use ("general_chat", "code_generation", etc.)
            config: Optional configuration overrides
            error_strategy: How to handle errors (STRICT, GRACEFUL, SILENT)
            rag_source: Optional RAG data source (for future RAG integration)
            auto_load_model: Whether to auto-load a model during init (default: True)
            enable_profiling: Whether to initialize profiling capabilities (default: False)
            
        Raises:
            ConfigurationError: If configuration is invalid
            GGUFModelLoadError: If specified model cannot be loaded
        """
        # CRITICAL: Initialize basic attributes FIRST, before any method calls
        self.error_strategy = error_strategy
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        
        # Initialize state early
        self.state = FrameworkState()
        self.rag_source = rag_source
        
        # NEW: Store profiling configuration
        self.auto_load_model = auto_load_model
        self.profiling_enabled = enable_profiling
        self.profilers = {}
        
        # Load configuration
        self.config = self._load_configuration(config)
        
        # Initialize components
        start_time = time.time()
        try:
            self._initialize_components()
            self._load_presets()
            self._load_model_profiles()
            
            # NEW: Initialize profiling if requested (after logger is set up)
            if enable_profiling:
                self._initialize_profiling_system()
            
            # Set up model and preset
            self._setup_preset(preset)
            
            # NEW: Only auto-load model if requested
            if self.auto_load_model:
                self._setup_model(model_path)
            
            self.state.initialization_time = time.time() - start_time
            self.logger.info(f"✅ GGUF Framework initialized in {self.state.initialization_time:.2f}s")
            self.logger.info(f"   Model: {self.state.current_model.name if self.state.current_model else 'None'}")
            self.logger.info(f"   Preset: {self.state.current_preset.name if self.state.current_preset else 'None'}")
            self.logger.info(f"   Profiling: {'Enabled' if self.profiling_enabled else 'Disabled'}")
            
        except Exception as e:
            error_msg = f"Failed to initialize GGUF Framework: {e}"
            self.state.last_error = str(e)
            self.logger.error(error_msg)
            
            handled_error = handle_error(
                self.error_strategy,
                ConfigurationError(error_msg),
                context="GGUFFramework initialization"
            )
            if handled_error:
                raise handled_error 
    
    
    def _load_configuration(self, user_config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Load framework configuration from settings.json and user overrides."""
        try:
            # Load default configuration
            settings_path = Path(__file__).parent / "config" / "settings.json"
            if settings_path.exists():
                default_config = validate_json_file(settings_path, error_strategy=self.error_strategy) or {}
            else:
                default_config = self._get_fallback_config()
            
            # Merge with user config
            config = default_config.copy()
            if user_config:
                config.update(user_config)
            
            return config
            
        except Exception as e:
            self.logger.warning(f"Failed to load configuration: {e}, using fallback")
            return self._get_fallback_config()
    
    def _get_fallback_config(self) -> Dict[str, Any]:
        """Enhanced fallback configuration with DeepSeek defaults."""
        return {
            "framework": {
                "default_preset": "general_chat",
                "error_strategy": "graceful"
            },
            "models": {
                "default_model_path": "C:\\Users\\Windows\\.cache\\lm-studio\\models\\lmstudio-community\\DeepSeek-Coder-V2-Lite-Instruct-GGUF",
                "default_model_file": "DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf",
                "default_full_path": "C:\\Users\\Windows\\.cache\\lm-studio\\models\\lmstudio-community\\DeepSeek-Coder-V2-Lite-Instruct-GGUF\\DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf",
                "fallback_models": [
                    "DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf",
                    "llama-2-7b-chat.Q4_0.gguf",
                    "mistral-7b-instruct-v0.1.Q4_0.gguf"
                ],
                "model_validation_timeout": 10.0
            },
            "presets": {
                "default_preset": "general_chat"
            },
            "generation_defaults": {
                "temperature": 0.7,
                "max_tokens": 1000,
                "top_p": 0.9,
                "top_k": 40,
                "repeat_penalty": 1.1
            }
        }
    
    def _initialize_components(self) -> None:
        """Initialize framework components."""
        # Initialize model discovery
        self.discovery = UnifiedDiscovery()
        self.state.available_models = self.discovery.find_models()
        
        # Initialize model loader
        self.model_loader = ModelLoader(
            config=self.config.get("models", {}),
            error_strategy=self.error_strategy
        )
        
        self.logger.debug(f"Discovered {len(self.state.available_models)} models")

    def _load_presets(self) -> None:
        """Load available presets from the presets directory - FIXED VERSION."""
        try:
            presets_dir = Path(__file__).parent / "presets"
            
            # Initialize presets dict first
            self.presets = {}
            self.state.available_presets = []
            
            # Try to create presets directory if it doesn't exist
            try:
                ensure_directory_exists(presets_dir, self.error_strategy)
            except Exception as e:
                self.logger.warning(f"Could not create presets directory: {e}")
                # Continue with default presets
            
            preset_files_loaded = 0
            
            # Load preset files if directory exists
            if presets_dir.exists():
                for preset_file in presets_dir.glob("*.json"):
                    if preset_file.name.startswith("__"):
                        continue
                        
                    try:
                        preset_data = validate_json_file(preset_file, error_strategy=self.error_strategy)
                        if preset_data:
                            preset_name = preset_file.stem
                            self.presets[preset_name] = preset_data
                            self.state.available_presets.append(preset_name)
                            preset_files_loaded += 1
                            self.logger.debug(f"Loaded preset: {preset_name}")
                    except Exception as e:
                        self.logger.warning(f"Failed to load preset file {preset_file}: {e}")
            
            # Always create essential default presets if none loaded
            if preset_files_loaded == 0:
                self.logger.info("No preset files found, creating essential defaults")
                self._create_essential_presets()
            else:
                # Ensure we have at least the essential presets
                essential_presets = ["general_chat", "code_generation", "text_analysis"]
                for essential in essential_presets:
                    if essential not in self.presets:
                        self.logger.info(f"Creating missing essential preset: {essential}")
                        self._create_single_preset(essential)
            
            self.logger.info(f"Loaded {len(self.presets)} presets: {list(self.presets.keys())}")
            
        except Exception as e:
            self.logger.error(f"Failed to load presets: {e}")
            # Emergency fallback - create absolute minimum
            self._create_emergency_preset()

    def _create_essential_presets(self) -> None:
        """Create the essential presets needed for basic operation."""
        essential_presets = {
            "general_chat": {
                "name": "general_chat",
                "description": "General conversation and Q&A",
                "category": "core",
                "system_prompt": "You are a helpful AI assistant.",
                "generation_params": {
                    "temperature": 0.7,
                    "max_tokens": 1000,
                    "top_p": 0.9,
                    "top_k": 40,
                    "repetition_penalty": 1.1
                },
                "response_format": "text",
                "metadata": {"auto_generated": True, "essential": True}
            },
            "code_generation": {
                "name": "code_generation",
                "description": "Code generation and programming assistance",
                "category": "technical",
                "system_prompt": "You are an expert programmer. Provide clear, working code solutions.",
                "generation_params": {
                    "temperature": 0.3,
                    "max_tokens": 2000,
                    "top_p": 0.95,
                    "top_k": 50,
                    "repetition_penalty": 1.05
                },
                "response_format": "text",
                "metadata": {"auto_generated": True, "essential": True}
            },
            "text_analysis": {
                "name": "text_analysis",
                "description": "Text analysis and processing tasks",
                "category": "analytical",
                "system_prompt": "You are an expert at analyzing and processing text. Provide detailed, accurate analysis.",
                "generation_params": {
                    "temperature": 0.5,
                    "max_tokens": 1500,
                    "top_p": 0.9,
                    "top_k": 40,
                    "repetition_penalty": 1.1
                },
                "response_format": "text",
                "metadata": {"auto_generated": True, "essential": True}
            }
        }
        
        for preset_name, preset_data in essential_presets.items():
            self.presets[preset_name] = preset_data
            self.state.available_presets.append(preset_name)
            self.logger.debug(f"Created essential preset: {preset_name}")

    def _create_single_preset(self, preset_name: str) -> None:
        """Create a single preset by name."""
        preset_templates = {
            "general_chat": {
                "description": "General conversation and Q&A",
                "category": "core",
                "system_prompt": "You are a helpful AI assistant.",
                "temperature": 0.7,
                "max_tokens": 1000
            },
            "code_generation": {
                "description": "Code generation and programming assistance",
                "category": "technical", 
                "system_prompt": "You are an expert programmer. Provide clear, working code solutions.",
                "temperature": 0.3,
                "max_tokens": 2000
            },
            "text_analysis": {
                "description": "Text analysis and processing tasks",
                "category": "analytical",
                "system_prompt": "You are an expert at analyzing and processing text.",
                "temperature": 0.5,
                "max_tokens": 1500
            }
        }
        
        template = preset_templates.get(preset_name, preset_templates["general_chat"])
        
        preset_data = {
            "name": preset_name,
            "description": template["description"],
            "category": template["category"],
            "system_prompt": template["system_prompt"],
            "generation_params": {
                "temperature": template["temperature"],
                "max_tokens": template["max_tokens"],
                "top_p": 0.9,
                "top_k": 40,
                "repetition_penalty": 1.1
            },
            "response_format": "text",
            "metadata": {"auto_generated": True}
        }
        
        self.presets[preset_name] = preset_data
        if preset_name not in self.state.available_presets:
            self.state.available_presets.append(preset_name)

    def _create_emergency_preset(self) -> None:
        """Create absolute minimum preset for emergency fallback."""
        emergency_preset = {
            "name": "emergency_default",
            "description": "Emergency fallback preset",
            "category": "core",
            "system_prompt": "You are a helpful AI assistant.",
            "generation_params": self.config.get("generation_defaults", {
                "temperature": 0.7,
                "max_tokens": 1000,
                "top_p": 0.9,
                "top_k": 40,
                "repetition_penalty": 1.1
            }),
            "response_format": "text",
            "metadata": {"emergency_fallback": True}
        }
        
        self.presets = {"emergency_default": emergency_preset}
        self.state.available_presets = ["emergency_default"]
        self.logger.warning("Using emergency preset fallback")

    def _initialize_profiling_system(self):
        """Initialize the model profiling system."""
        try:
            # Import profilers
            from llm.gguf.model_profiling.profilers.basic.sentiment_basic_profiler import SentimentBasicProfiler
            from llm.gguf.model_profiling.profilers.basic.json_basic_profiler import JSONBasicProfiler
            from llm.gguf.model_profiling.profilers.basic.code_basic_profiler import CodeBasicProfiler
            
            # Initialize profilers
            self.profilers = {
                'sentiment_basic': SentimentBasicProfiler(),
                'json_basic': JSONBasicProfiler(),
                'code_basic': CodeBasicProfiler()
            }
            
            self.logger.info(f"✅ Profiling system initialized with {len(self.profilers)} profilers")
            
        except ImportError as e:
            self.logger.warning(f"Profiling system not available: {e}")
            self.profilers = {}

    def profile_current_model(self, profilers: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Profile the currently loaded model.
        
        Args:
            profilers: List of profiler names to run (None = all available)
            
        Returns:
            Dictionary mapping profiler names to ProfilerResult objects
        """
        if not self.profiling_enabled:
            raise RuntimeError("Profiling not enabled. Initialize with enable_profiling=True")
        
        if not self.is_ready():
            raise RuntimeError("No model loaded. Load a model first.")
        
        if not self.profilers:
            raise RuntimeError("No profilers available")
        
        # Determine which profilers to run
        profilers_to_run = profilers or list(self.profilers.keys())
        
        # Validate requested profilers
        invalid_profilers = [p for p in profilers_to_run if p not in self.profilers]
        if invalid_profilers:
            raise ValueError(f"Unknown profilers: {invalid_profilers}")
        
        self.logger.info(f"🔍 Profiling current model with {len(profilers_to_run)} profilers")
        
        results = {}
        for profiler_name in profilers_to_run:
            try:
                profiler = self.profilers[profiler_name]
                self.logger.info(f"  Running {profiler_name}...")
                
                # The profiler will call self.chat() which now works correctly
                result = profiler.profile_model(self)
                
                if result and result.success:
                    results[profiler_name] = result
                    score = getattr(result.metrics, 'quality_score', 0.0) if hasattr(result, 'metrics') else 0.0
                    self.logger.info(f"  ✅ {profiler_name}: {score:.3f}")
                else:
                    error_msg = result.error_message if result else "Unknown error"
                    self.logger.error(f"  ❌ {profiler_name} failed: {error_msg}")
                    
            except Exception as e:
                self.logger.error(f"  ❌ {profiler_name} exception: {e}")
        
        return results

    def load_model_for_profiling(self, model_path: str) -> bool:
        """
        Load a model specifically for profiling (unloads any existing model first).
        
        Args:
            model_path: Path to the model to load
            
        Returns:
            True if model loaded successfully
        """
        try:
            # Unload any existing model first
            if self.state.current_model and hasattr(self.model_loader, 'unload_model'):
                self.model_loader.unload_model()
                self.state.current_model = None
                self.state.is_ready = False
            
            # Load the new model
            success = self.load_model(model_path)
            
            if success:
                self.logger.info(f"✅ Model loaded for profiling: {Path(model_path).name}")
            else:
                self.logger.error(f"❌ Failed to load model for profiling: {model_path}")
            
            return success
            
        except Exception as e:
            self.logger.error(f"Error loading model for profiling: {e}")
            return False


    def _create_default_preset(self) -> None:
        """Create a default general_chat preset."""
        default_preset = {
            "name": "general_chat",
            "description": "General conversation and Q&A",
            "generation_params": self.config.get("generation_defaults", {}),
            "system_prompt": "You are a helpful AI assistant.",
            "response_format": "text"
        }
        self.presets = {"general_chat": default_preset}
        self.state.available_presets = ["general_chat"]
        self.logger.info("Created default general_chat preset")
    
    def _load_model_profiles(self) -> None:
        """Load model profiles from model_profiles.json if available."""
        try:
            profiles_path = Path(__file__).parent / "model_profiling" / "profiles" / "model_profiles.json"
            if profiles_path.exists():
                self.state.model_profiles = validate_json_file(profiles_path, error_strategy=self.error_strategy) or {}
                self.logger.info(f"Loaded profiles for {len(self.state.model_profiles)} models")
            else:
                self.state.model_profiles = {}
                self.logger.debug("No model profiles found - will use fallback selection")
                
        except Exception as e:
            self.logger.warning(f"Failed to load model profiles: {e}")
            self.state.model_profiles = {}
    
    def _setup_preset(self, preset_name: str) -> None:
        """Set up the specified preset."""
        if preset_name in self.presets:
            preset_data = self.presets[preset_name]
            
            # Map preset_type string to enum
            preset_type_str = preset_data.get("category", "conversational")
            try:
                # Try to map category to PresetType enum
                preset_type_mapping = {
                    "core": PresetType.CONVERSATIONAL,
                    "technical": PresetType.CODING,
                    "content": PresetType.CREATIVE,
                    "communication": PresetType.ANALYTICAL,
                    "reasoning": PresetType.ANALYTICAL
                }
                preset_type = preset_type_mapping.get(preset_type_str, PresetType.CONVERSATIONAL)
            except:
                preset_type = PresetType.CONVERSATIONAL
            
            self.state.current_preset = PresetConfig(
                name=preset_data.get("name", preset_name),
                preset_type=preset_type,
                description=preset_data.get("description", ""),
                system_prompt=preset_data.get("system_prompt", ""),
                # Map generation_params to individual fields
                temperature=preset_data.get("generation_params", {}).get("temperature", 0.7),
                max_tokens=preset_data.get("generation_params", {}).get("max_tokens", 1024),
                top_p=preset_data.get("generation_params", {}).get("top_p", 0.9),
                top_k=preset_data.get("generation_params", {}).get("top_k", 50),
                repeat_penalty=preset_data.get("generation_params", {}).get("repetition_penalty", 1.1),
                # Optional fields
                required_capabilities=preset_data.get("profiler_requirements", {}).keys() if preset_data.get("profiler_requirements") else [],
                profiler_weights=preset_data.get("profiler_requirements", {}),
                metadata=preset_data.get("metadata", {})
            )
            self.logger.debug(f"Set preset: {preset_name}")
        else:
            self.logger.warning(f"Preset '{preset_name}' not found, using default")
            self._setup_preset("general_chat")
    
    def _setup_model(self, model_path: Optional[str]) -> None:
        """Set up the model (specific path or best available)."""
        if model_path:
            # Load specific model
            success = self._load_specific_model(model_path)
            if not success:
                self.logger.warning(f"Failed to load specified model: {model_path}")
                self._load_best_available_model()
        else:
            # Auto-select best model
            self._load_best_available_model()
    
    def _load_specific_model(self, model_path: str) -> bool:
        """Load a specific model by path."""
        try:
            # Validate path
            if not os.path.exists(model_path):
                raise GGUFModelLoadError(f"Model file not found: {model_path}")
            
            # Load model
            success = self.model_loader.load_model(model_path)
            if success:
                # Create ModelInfo
                self.state.current_model = ModelInfo(
                    name=os.path.basename(model_path),
                    path=model_path,
                    size_mb=os.path.getsize(model_path) / (1024 * 1024),
                    model_id=f"manual_{hash(model_path)}",
                    is_valid=True
                )
                self.state.is_ready = True
                return True
            else:
                return False
                
        except Exception as e:
            self.logger.error(f"Failed to load model {model_path}: {e}")
            return False
    
    def _load_best_available_model(self) -> None:
        """Load the best available model based on profiles or fallback."""
        try:
            if self.state.model_profiles and self.state.current_preset:
                # Use profile-based selection
                best_model = self._select_model_by_profile()
            else:
                # Use fallback selection
                best_model = self._select_fallback_model()
            
            if best_model:
                success = self.model_loader.load_model(best_model.path)
                if success:
                    self.state.current_model = best_model
                    self.state.is_ready = True
                    self.logger.info(f"Loaded model: {best_model.name}")
                else:
                    self.logger.error(f"Failed to load best model: {best_model.name}")
            else:
                self.logger.warning("No suitable model found")
                
        except Exception as e:
            self.logger.error(f"Failed to load best available model: {e}")
    
    def _select_model_by_profile(self) -> Optional[ModelInfo]:
        """Select best model based on profiles and current preset."""
        # This is where intelligent selection happens
        # For now, implement simple "best overall" selection
        best_model = None
        best_score = 0.0
        
        for model in self.state.available_models:
            if model.model_id in self.state.model_profiles:
                # Calculate overall score for this model
                profile = self.state.model_profiles[model.model_id]
                overall_score = self._calculate_model_score(profile)
                
                if overall_score > best_score:
                    best_score = overall_score
                    best_model = model
        
        return best_model
    
    def _calculate_model_score(self, profile: Dict) -> float:
        """Calculate overall score for a model profile."""
        # Simple implementation - can be enhanced with preset-specific weighting
        profiler_results = profile.get("profiler_results", {})
        if not profiler_results:
            return 0.0
        
        scores = [result.get("score", 0.0) for result in profiler_results.values() if result.get("success", False)]
        return sum(scores) / len(scores) if scores else 0.0
    
    
    def _select_fallback_model(self) -> Optional[ModelInfo]:
        """Enhanced fallback model selection using configuration."""
        if not self.state.available_models:
            return None
        
        # 1. Try configured full path first (most specific)
        default_full_path = self.config.get("models", {}).get("default_full_path")
        if default_full_path:
            for model in self.state.available_models:
                if model.path == default_full_path or default_full_path in model.path:
                    self.logger.info(f"Selected configured full path model: {model.name}")
                    return model
        
        # 2. Try preset-specific preferred models
        if self.state.current_preset:
            preset_name = self.state.current_preset.name
            preset_config = self.config.get("presets", {}).get("preset_definitions", {}).get(preset_name, {})
            preferred_models = preset_config.get("preferred_models", [])
            
            for preferred_model in preferred_models:
                for model in self.state.available_models:
                    if preferred_model in model.path or preferred_model in model.name:
                        self.logger.info(f"Selected preset-preferred model: {model.name}")
                        return model
        
        # 3. Try configured default model file
        default_model_file = self.config.get("models", {}).get("default_model_file")
        if default_model_file:
            for model in self.state.available_models:
                if default_model_file in model.path or default_model_file in model.name:
                    self.logger.info(f"Selected configured default model: {model.name}")
                    return model
        
        # 4. Try fallback models in order
        fallback_models = self.config.get("models", {}).get("fallback_models", [])
        for fallback_model in fallback_models:
            for model in self.state.available_models:
                if fallback_model in model.path or fallback_model in model.name:
                    self.logger.info(f"Selected fallback model: {model.name}")
                    return model
        
        # 5. Use first available model
        first_model = self.state.available_models[0]
        self.logger.info(f"Using first available model: {first_model.name}")
        return first_model
    
    
    # === PUBLIC API ===
    def chat(self, message: str, **kwargs) -> GGUFResponse:
        """
        Main chat interface - FIXED to handle GGUFResponse objects properly.
        
        Args:
            message: User message/prompt
            **kwargs: Optional generation parameters
            
        Returns:
            GGUFResponse with model's response and metadata
        """
        if not self.state.is_ready or not self.state.current_model:
            return GGUFResponse(
                content="",
                success=False,
                error_message="No model loaded - framework not ready",
                response_time=0.0,
                metadata={"error": "not_ready"}
            )
        
        try:
            start_time = time.time()
            
            # Prepare generation parameters
            gen_params = self._prepare_generation_params(kwargs)
            
            # Add system prompt if available
            if self.state.current_preset and self.state.current_preset.system_prompt:
                full_prompt = f"{self.state.current_preset.system_prompt}\n\nUser: {message}\nAssistant:"
            else:
                full_prompt = message
            
            # CRITICAL FIX: ModelLoader.generate() returns GGUFResponse, handle properly
            model_response = self.model_loader.generate(full_prompt, **gen_params)
            execution_time = time.time() - start_time
            
            # Check if ModelLoader returned a GGUFResponse object (it should)
            if isinstance(model_response, GGUFResponse):
                # Update timing and metadata if needed
                if model_response.execution_time == 0.0:
                    model_response.execution_time = execution_time
                    model_response.response_time = execution_time
                
                # Add framework metadata
                if not model_response.metadata:
                    model_response.metadata = {}
                model_response.metadata.update({
                    "generation_params": gen_params,
                    "preset_used": self.state.current_preset.name if self.state.current_preset else None,
                    "rag_source": self.rag_source,
                    "framework_version": "2.0.1"
                })
                
                # Set preset_used if not already set
                if not hasattr(model_response, 'preset_used') or not model_response.preset_used:
                    if self.state.current_preset:
                        model_response.preset_used = self.state.current_preset.name
                
                return model_response
            
            else:
                # Fallback: ModelLoader returned a string (shouldn't happen with your code)
                content = str(model_response) if model_response else ""
                success = bool(content)
                error_message = None if success else "Empty response from model"
                
                return GGUFResponse(
                    content=content,
                    success=success,
                    error_message=error_message,
                    execution_time=execution_time,
                    response_time=execution_time,
                    model_used=self.state.current_model.name,
                    preset_used=self.state.current_preset.name if self.state.current_preset else None,
                    model_info=self.state.current_model,
                    metadata={
                        "generation_params": gen_params,
                        "model_path": self.state.current_model.path,
                        "rag_source": self.rag_source,
                        "framework_version": "2.0.1"
                    }
                )
            
        except Exception as e:
            error_msg = f"Chat generation failed: {e}"
            self.logger.error(error_msg)
            
            return GGUFResponse(
                content="",
                success=False,
                error_message=error_msg,
                execution_time=time.time() - start_time if 'start_time' in locals() else 0.0,
                response_time=time.time() - start_time if 'start_time' in locals() else 0.0,
                metadata={"error": "generation_failed", "original_error": str(e), "framework_version": "2.0.1"}
            )
    
    def _prepare_generation_params(self, user_kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare generation parameters from preset and user overrides."""
        # Start with framework defaults
        params = self.config.get("generation_defaults", {}).copy()
        
        # Apply preset parameters
        if self.state.current_preset:
            preset_params = {
                "temperature": self.state.current_preset.temperature,
                "max_tokens": self.state.current_preset.max_tokens,
                "top_p": self.state.current_preset.top_p,
                "top_k": self.state.current_preset.top_k,
                "repeat_penalty": self.state.current_preset.repeat_penalty
            }
            params.update(preset_params)
        
        # Apply user overrides
        params.update(user_kwargs)
        
        return params
    
    def load_model(self, model_path: str) -> bool:
        """
        Load a specific model.
        
        Args:
            model_path: Path to the GGUF model file
            
        Returns:
            bool: True if model loaded successfully
        """
        return self._load_specific_model(model_path)
    
    def set_preset(self, preset_name: str) -> bool:
        """
        Change the active preset.
        
        Args:
            preset_name: Name of the preset to activate
            
        Returns:
            bool: True if preset set successfully
        """
        if preset_name in self.presets:
            self._setup_preset(preset_name)
            self.logger.info(f"Switched to preset: {preset_name}")
            return True
        else:
            self.logger.warning(f"Preset '{preset_name}' not found")
            return False
    
    def get_model_info(self) -> Optional[ModelInfo]:
        """Get information about the currently loaded model."""
        return self.state.current_model
    
    def get_available_presets(self) -> List[str]:
        """Get list of available presets."""
        return self.state.available_presets.copy()
    
    def get_available_models(self) -> List[ModelInfo]:
        """Get list of available models."""
        return self.state.available_models.copy()
    
    def is_ready(self) -> bool:
        """Check if framework is ready for chat interactions."""
        return self.state.is_ready and self.state.current_model is not None
    
    def get_status(self) -> Dict[str, Any]:
        """Get detailed framework status."""
        return {
            "ready": self.is_ready(),
            "current_model": self.state.current_model.name if self.state.current_model else None,
            "current_preset": self.state.current_preset.name if self.state.current_preset else None,
            "available_models": len(self.state.available_models),
            "available_presets": len(self.state.available_presets),
            "model_profiles_loaded": len(self.state.model_profiles),
            "initialization_time": self.state.initialization_time,
            "last_error": self.state.last_error,
            "rag_source": self.rag_source
        }
    
    def __repr__(self) -> str:
        """String representation of the framework."""
        model_name = self.state.current_model.name if self.state.current_model else "None"
        preset_name = self.state.current_preset.name if self.state.current_preset else "None"
        return f"GGUFFramework(model='{model_name}', preset='{preset_name}', ready={self.is_ready()})"


# === CONVENIENCE FUNCTIONS ===

def create_framework(preset: str = "general_chat", **kwargs) -> GGUFFramework:
    """
    Convenience function to create a GGUF framework instance.
    
    Args:
        preset: Task preset to use
        **kwargs: Additional initialization parameters
        
    Returns:
        Configured GGUFFramework instance
    """
    return GGUFFramework(preset=preset, **kwargs)


def quick_chat(message: str, preset: str = "general_chat") -> str:
    """
    Quick chat function for simple interactions.
    
    Args:
        message: User message
        preset: Task preset to use
        
    Returns:
        Model response as string
    """
    framework = GGUFFramework(preset=preset)
    response = framework.chat(message)
    return response.content if response.success else f"Error: {response.error_message}"


def profile_model(model_path: str, 
                 profilers: Optional[List[str]] = None,
                 preset: str = "general_chat") -> Dict[str, Any]:
    """
    Convenience function to profile a single model.
    
    Args:
        model_path: Path to the model to profile
        profilers: List of profiler names to run (None = all)
        preset: Preset to use for profiling
        
    Returns:
        Dictionary mapping profiler names to ProfilerResult objects
    """
    # Create framework with profiling enabled, no auto-loading
    framework = GGUFFramework(
        preset=preset,
        auto_load_model=False,  # Don't auto-load
        enable_profiling=True   # Enable profiling
    )
    
    try:
        # Load the specific model
        if not framework.load_model_for_profiling(model_path):
            raise RuntimeError(f"Failed to load model: {model_path}")
        
        # Profile the model
        results = framework.profile_current_model(profilers)
        
        return results
        
    finally:
        # Clean up
        try:
            if hasattr(framework.model_loader, 'unload_model'):
                framework.model_loader.unload_model()
        except:
            pass

def profile_multiple_models(model_paths: List[str],
                           profilers: Optional[List[str]] = None,
                           preset: str = "general_chat") -> Dict[str, Dict[str, Any]]:
    """
    Profile multiple models in sequence.
    
    Args:
        model_paths: List of model paths to profile
        profilers: List of profiler names to run (None = all)
        preset: Preset to use for profiling
        
    Returns:
        Dictionary mapping model names to profiling results
    """
    # Create framework with profiling enabled, no auto-loading
    framework = GGUFFramework(
        preset=preset,
        auto_load_model=False,
        enable_profiling=True
    )
    
    results = {}
    
    for model_path in model_paths:
        model_name = Path(model_path).name
        
        try:
            print(f"🔍 Profiling {model_name}...")
            
            # Load model
            if not framework.load_model_for_profiling(model_path):
                print(f"❌ Failed to load {model_name}")
                continue
            
            # Profile model
            model_results = framework.profile_current_model(profilers)
            results[model_name] = model_results
            
            # Calculate overall score for summary
            if model_results:
                scores = []
                for result in model_results.values():
                    if hasattr(result, 'metrics') and hasattr(result.metrics, 'quality_score'):
                        scores.append(result.metrics.quality_score)
                
                avg_score = sum(scores) / len(scores) if scores else 0.0
                print(f"✅ {model_name}: {avg_score:.3f}")
            else:
                print(f"❌ {model_name}: No successful profiler results")
                
        except Exception as e:
            print(f"❌ {model_name} failed: {e}")
            
        finally:
            # Unload model
            try:
                framework.model_loader.unload_model()
            except:
                pass
    
    return results


# === TESTING AND EXAMPLES ===

if __name__ == "__main__":
    print("🔧 GGUF Framework - Main API Testing")
    print("=" * 50)
    
    # Test basic initialization
    print("\n🔍 Testing framework initialization...")
    try:
        framework = GGUFFramework()
        print(f"✅ Framework initialized: {framework}")
        print(f"   Status: {framework.get_status()}")
        
        if framework.is_ready():
            # Test chat method
            print("\n🗨️ Testing chat method...")
            response = framework.chat("Hello! How are you today?")
            print(f"✅ Chat response: {response.content[:100]}...")
            print(f"   Success: {response.success}")
            print(f"   Execution time: {response.execution_time:.3f}s")
            
            # Test preset switching
            print("\n🔄 Testing preset switching...")
            available_presets = framework.get_available_presets()
            print(f"Available presets: {available_presets}")
            
        else:
            print("❌ Framework not ready - no models available")
            
    except Exception as e:
        print(f"❌ Test failed: {e}")
    
    print("\n✨ GGUF Framework ready for use!")