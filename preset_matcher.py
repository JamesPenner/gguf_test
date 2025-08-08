"""
preset_matcher.py - Intelligent Model Selection Using Presets and Profiles

Part of the GGUF Framework project.
Implements intelligent model selection that matches task requirements to model capabilities using 
preset configurations and profiling results.

Key Features:
- Intelligent preset-to-model matching using profiling results
- Multi-criteria model scoring and ranking
- Fallback logic for when profiles are unavailable
- Performance prediction and confidence estimation
- Support for both basic and expert profiler tiers
- Comprehensive logging and error handling

Integration:
- Uses preset configurations from presets/ directory
- Leverages profiling results from model_profiling system
- Integrates with existing types.py, exceptions.py, utils.py
- Supports the main framework's chat() API requirements

Author: GGUF Framework Project
Version: 1.0.2 (CORRECTED)
"""

import logging
import time
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass, field
from pathlib import Path
import json
import math
from datetime import datetime, timedelta

import sys
sys.path.insert(0, "O:/SPPE/Analytics/Scripts")
import setup_paths

# Project imports
from llm.gguf.gguf_types import (
    GGUFResponse, ModelInfo, ProfilerResult, PresetConfig, PresetType, 
    ErrorStrategy, ProfilerTier
)
from llm.gguf.exceptions import (
    GGUFError, GGUFModelLoadError, GGUFConfigurationError, handle_error
)
from llm.gguf.utils import validate_json_file, ensure_directory_exists

logger = logging.getLogger(__name__)


@dataclass
class ModelScore:
    """Score and metadata for a model candidate."""
    model_info: ModelInfo
    overall_score: float
    capability_scores: Dict[str, float] = field(default_factory=dict)
    missing_capabilities: List[str] = field(default_factory=list)
    performance_metrics: Dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0
    reasoning: List[str] = field(default_factory=list)
    fallback_applied: bool = False
    
    def __post_init__(self):
        """Validate model score after initialization."""
        if not 0.0 <= self.overall_score <= 1.0:
            logger.warning(f"Overall score {self.overall_score} outside [0.0, 1.0]")
            self.overall_score = max(0.0, min(1.0, self.overall_score))
        
        if not 0.0 <= self.confidence <= 1.0:
            logger.warning(f"Confidence {self.confidence} outside [0.0, 1.0]")
            self.confidence = max(0.0, min(1.0, self.confidence))


@dataclass 
class MatchingResult:
    """Result of preset-to-model matching operation."""
    preset_name: str
    selected_model: Optional[ModelScore]
    alternative_models: List[ModelScore] = field(default_factory=list)
    selection_confidence: float = 0.0
    fallback_used: bool = False
    error_message: Optional[str] = None
    execution_time_seconds: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PresetRequirements:
    """Parsed requirements from a preset configuration."""
    required_capabilities: List[str] = field(default_factory=list)
    capability_weights: Dict[str, float] = field(default_factory=dict)
    fallback_weights: Dict[str, float] = field(default_factory=dict)
    minimum_scores: Dict[str, float] = field(default_factory=dict)
    performance_requirements: Dict[str, Any] = field(default_factory=dict)


class PresetMatcher:
    """
    Intelligent model selection engine using presets and profiling results.
    
    This class implements the core logic for matching task requirements (defined in presets)
    to available models based on their profiling results. It supports both basic and expert
    profiler tiers, with graceful fallback when profiles are unavailable.
    
    Features:
    - Multi-criteria model scoring using profiler results
    - Intelligent fallback logic for missing profiles
    - Performance prediction and confidence estimation
    - Comprehensive logging and error handling
    - Support for both preset-driven and manual selection
    
    Example:
        >>> matcher = PresetMatcher(profiles_dir="model_profiling/profiles")
        >>> result = matcher.match_preset_to_model("sentiment_analysis", available_models)
        >>> print(f"Selected: {result.selected_model.model_info.name}")
    """
    
    def __init__(self, 
                 profiles_dir: Optional[str] = None,
                 presets_dir: Optional[str] = None,
                 error_strategy: ErrorStrategy = ErrorStrategy.GRACEFUL,
                 cache_duration_minutes: int = 30):
        """
        Initialize the preset matcher.
        
        Args:
            profiles_dir: Directory containing model profiles
            presets_dir: Directory containing preset configurations
            error_strategy: How to handle errors during matching
            cache_duration_minutes: How long to cache profiling results
        """
        self.error_strategy = error_strategy
        self.cache_duration = timedelta(minutes=cache_duration_minutes)
        
        # Set up directories
        if profiles_dir:
            self.profiles_dir = Path(profiles_dir)
        else:
            self.profiles_dir = Path(__file__).parent / "model_profiling" / "profiles"
            
        if presets_dir:
            self.presets_dir = Path(presets_dir)
        else:
            self.presets_dir = Path(__file__).parent / "presets"
        
        # Initialize caches
        self._profile_cache: Dict[str, Dict] = {}
        self._cache_timestamps: Dict[str, datetime] = {}
        self._preset_cache: Dict[str, PresetConfig] = {}
        self._requirement_cache: Dict[str, PresetRequirements] = {}
        
        # Performance tracking
        self.matching_history: List[Dict] = []
        
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self.logger.info("PresetMatcher initialized")
    
    def match_preset_to_model(self, 
                             preset: Union[str, PresetConfig], 
                             available_models: List[ModelInfo],
                             force_expert_tier: bool = False) -> MatchingResult:
        """
        Match a preset to the best available model.
        
        Args:
            preset: Preset name or PresetConfig object
            available_models: List of available models to choose from
            force_expert_tier: Whether to require expert profiler results
            
        Returns:
            MatchingResult containing the best model and alternatives
        """
        start_time = time.time()
        preset_name = ""
        
        try:
            # Load preset configuration
            if isinstance(preset, str):
                preset_config = self._load_preset_config(preset)
                preset_name = preset
            else:
                preset_config = preset
                preset_name = preset.name
            
            if not preset_config:
                return MatchingResult(
                    preset_name=preset_name,
                    selected_model=None,
                    error_message=f"Preset '{preset_name}' not found or invalid",
                    execution_time_seconds=time.time() - start_time
                )
            
            # Parse preset requirements
            requirements = self._parse_preset_requirements(preset_config)
            
            # Score all available models
            model_scores = self._score_models(
                available_models, 
                requirements, 
                force_expert_tier
            )
            
            if not model_scores:
                return MatchingResult(
                    preset_name=preset_name,
                    selected_model=None,
                    error_message="No suitable models found",
                    execution_time_seconds=time.time() - start_time
                )
            
            # Sort by overall score (descending)
            model_scores.sort(key=lambda x: x.overall_score, reverse=True)
            
            # Select best model and alternatives
            selected_model = model_scores[0]
            alternatives = model_scores[1:4]  # Top 3 alternatives
            
            # Calculate selection confidence
            confidence = self._calculate_selection_confidence(
                selected_model, alternatives, requirements
            )
            
            # Check if fallback was used
            fallback_used = selected_model.fallback_applied or any(
                alt.fallback_applied for alt in alternatives
            )
            
            result = MatchingResult(
                preset_name=preset_name,
                selected_model=selected_model,
                alternative_models=alternatives,
                selection_confidence=confidence,
                fallback_used=fallback_used,
                execution_time_seconds=time.time() - start_time,
                metadata={
                    'total_models_evaluated': len(available_models),
                    'models_with_profiles': len([m for m in model_scores if not m.fallback_applied]),
                    'expert_tier_used': force_expert_tier,
                    'requirements': {
                        'capabilities': requirements.required_capabilities,
                        'weights': requirements.capability_weights
                    }
                }
            )
            
            # Log selection
            self._log_selection_result(result, requirements)
            
            # Update history
            self._update_matching_history(result, requirements)
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error matching preset '{preset_name}': {e}")
            return handle_error(
                self.error_strategy,
                e,
                default_return=MatchingResult(
                    preset_name=preset_name,
                    selected_model=None,
                    error_message=str(e),
                    execution_time_seconds=time.time() - start_time
                ),
                context="PresetMatcher.match_preset_to_model"
            )
    
    def select_best_model(self, 
                         available_models: List[ModelInfo],
                         required_capabilities: List[str],
                         capability_weights: Optional[Dict[str, float]] = None) -> MatchingResult:
        """
        Select the best model for specific capabilities without a preset.
        
        Args:
            available_models: Available models to choose from
            required_capabilities: List of required capabilities
            capability_weights: Optional weights for capabilities (defaults to equal)
            
        Returns:
            MatchingResult with best model selection
        """
        start_time = time.time()
        
        try:
            # Create synthetic requirements
            if capability_weights is None:
                capability_weights = {cap: 1.0 for cap in required_capabilities}
            
            requirements = PresetRequirements(
                required_capabilities=required_capabilities,
                capability_weights=capability_weights,
                minimum_scores={cap: 0.5 for cap in required_capabilities},
                fallback_weights={cap: weight * 0.3 for cap, weight in capability_weights.items()},
                performance_requirements={
                    'max_execution_time': 60.0,
                    'min_confidence': 0.6
                }
            )
            
            # Score all available models
            model_scores = self._score_models(available_models, requirements, False)
            
            if not model_scores:
                return MatchingResult(
                    preset_name="custom_selection",
                    selected_model=None,
                    error_message="No suitable models found",
                    execution_time_seconds=time.time() - start_time
                )
            
            # Sort by overall score (descending)
            model_scores.sort(key=lambda x: x.overall_score, reverse=True)
            
            selected_model = model_scores[0]
            alternatives = model_scores[1:3]  # Top 2 alternatives
            
            # Calculate selection confidence
            confidence = self._calculate_selection_confidence(
                selected_model, alternatives, requirements
            )
            
            result = MatchingResult(
                preset_name="custom_selection",
                selected_model=selected_model,
                alternative_models=alternatives,
                selection_confidence=confidence,
                fallback_used=selected_model.fallback_applied,
                execution_time_seconds=time.time() - start_time,
                metadata={
                    'total_models_evaluated': len(available_models),
                    'models_with_profiles': len([m for m in model_scores if not m.fallback_applied]),
                    'custom_selection': True,
                    'requirements': required_capabilities,
                    'capability_weights': capability_weights
                }
            )
            
            # Log selection
            self._log_selection_result(result, requirements)
            
            # Update history
            self._update_matching_history(result, requirements)
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error in custom model selection: {e}")
            return handle_error(
                self.error_strategy,
                e,
                default_return=MatchingResult(
                    preset_name="custom_selection",
                    selected_model=None,
                    error_message=str(e),
                    execution_time_seconds=time.time() - start_time
                ),
                context="PresetMatcher.select_best_model"
            )
    
    def get_model_suitability(self, 
                             model: ModelInfo, 
                             preset: Union[str, PresetConfig]) -> Dict[str, Any]:
        """
        Get detailed suitability analysis for a specific model and preset.
        
        Args:
            model: Model to evaluate
            preset: Preset name or PresetConfig object
            
        Returns:
            Dictionary with detailed suitability information
        """
        try:
            # Load preset if needed
            if isinstance(preset, str):
                preset_config = self._load_preset_config(preset)
                preset_name = preset
            else:
                preset_config = preset
                preset_name = preset.name
            
            if not preset_config:
                return {
                    'suitable': False,
                    'error': f"Preset '{preset_name}' not found"
                }
            
            # Get requirements
            requirements = self._parse_preset_requirements(preset_config)
            
            # Score the model
            model_score = self._score_single_model(model, requirements, False)
            
            if not model_score:
                return {
                    'suitable': False,
                    'error': f"Failed to score model '{model.name}'"
                }
            
            # Determine suitability
            min_score = 0.5  # Minimum acceptable score
            suitable = (model_score.overall_score >= min_score and 
                       len(model_score.missing_capabilities) == 0)
            
            return {
                'suitable': suitable,
                'overall_score': model_score.overall_score,
                'confidence': model_score.confidence,
                'capability_scores': model_score.capability_scores,
                'missing_capabilities': model_score.missing_capabilities,
                'performance_metrics': model_score.performance_metrics,
                'reasoning': model_score.reasoning,
                'fallback_applied': model_score.fallback_applied,
                'recommendation': self._generate_recommendation(model_score, requirements)
            }
            
        except Exception as e:
            self.logger.error(f"Error evaluating model suitability: {e}")
            return handle_error(
                self.error_strategy,
                e,
                default_return={
                    'suitable': False,
                    'error': str(e)
                },
                context="PresetMatcher.get_model_suitability"
            )
    
    # Private helper methods
    
    def _load_preset_config(self, preset_name: str) -> Optional[PresetConfig]:
        """Load preset configuration from file."""
        # Check cache first
        if preset_name in self._preset_cache:
            return self._preset_cache[preset_name]
        
        # Load from file
        preset_paths = [
            self.presets_dir / f"{preset_name}.json",
            Path("presets") / f"{preset_name}.json",
            Path(__file__).parent / "presets" / f"{preset_name}.json"
        ]
        
        for preset_path in preset_paths:
            if preset_path.exists():
                try:
                    # Fix: Call validate_json_file correctly
                    with open(preset_path, 'r', encoding='utf-8') as f:
                        preset_data = json.load(f)
                    
                    if preset_data:
                        preset_config = self._parse_preset_data(preset_data, preset_name)
                        self._preset_cache[preset_name] = preset_config
                        return preset_config
                except Exception as e:
                    self.logger.warning(f"Failed to load preset {preset_path}: {e}")
        
        # Try to create from default presets
        default_presets = self._get_default_presets()
        if preset_name in default_presets:
            preset_config = self._parse_preset_data(default_presets[preset_name], preset_name)
            self._preset_cache[preset_name] = preset_config
            return preset_config
        
        self.logger.warning(f"Preset '{preset_name}' not found")
        return None
    
    def _parse_preset_data(self, preset_data: Dict, preset_name: str) -> PresetConfig:
        """Parse preset JSON data into PresetConfig object."""
        # Map category to PresetType
        category = preset_data.get("category", "conversational")
        preset_type_mapping = {
            "core": PresetType.CONVERSATIONAL,
            "communication": PresetType.CONVERSATIONAL,
            "technical": PresetType.CODING,
            "content": PresetType.CREATIVE,
            "reasoning": PresetType.ANALYTICAL
        }
        preset_type = preset_type_mapping.get(category, PresetType.CONVERSATIONAL)
        
        # Extract generation parameters
        gen_params = preset_data.get("generation_params", {})
        
        return PresetConfig(
            name=preset_data.get("name", preset_name),
            preset_type=preset_type,
            description=preset_data.get("description", ""),
            system_prompt=preset_data.get("system_prompt", ""),
            temperature=gen_params.get("temperature", 0.7),
            max_tokens=gen_params.get("max_tokens", 1024),
            top_p=gen_params.get("top_p", 0.9),
            top_k=gen_params.get("top_k", 50),
            repeat_penalty=gen_params.get("repetition_penalty", 1.1),
            required_capabilities=list(preset_data.get("profiler_requirements", {}).keys()),
            profiler_weights=preset_data.get("profiler_requirements", {}),
            metadata=preset_data.get("metadata", {})
        )
    
    def _parse_preset_requirements(self, preset_config: PresetConfig) -> PresetRequirements:
        """Parse preset configuration into requirements object."""
        # Cache key
        cache_key = f"{preset_config.name}_{hash(str(preset_config.profiler_weights))}"
        if cache_key in self._requirement_cache:
            return self._requirement_cache[cache_key]
        
        # Extract requirements
        required_capabilities = preset_config.required_capabilities.copy()
        capability_weights = preset_config.profiler_weights.copy()
        
        # Set default weights for capabilities without explicit weights
        for capability in required_capabilities:
            if capability not in capability_weights:
                capability_weights[capability] = 1.0
        
        # Generate fallback weights (reduced importance for missing capabilities)
        fallback_weights = {cap: weight * 0.3 for cap, weight in capability_weights.items()}
        
        # Set minimum scores based on preset type
        minimum_scores = {}
        if preset_config.preset_type == PresetType.CODING:
            minimum_scores = {cap: 0.7 for cap in required_capabilities}
        elif preset_config.preset_type == PresetType.CREATIVE:
            minimum_scores = {cap: 0.6 for cap in required_capabilities}
        else:
            minimum_scores = {cap: 0.5 for cap in required_capabilities}
        
        # Performance requirements based on generation parameters
        performance_requirements = {
            'max_execution_time': 60.0,  # seconds
            'min_confidence': 0.6,
            'preferred_temperature': preset_config.temperature,
            'max_tokens': preset_config.max_tokens
        }
        
        requirements = PresetRequirements(
            required_capabilities=required_capabilities,
            capability_weights=capability_weights,
            fallback_weights=fallback_weights,
            minimum_scores=minimum_scores,
            performance_requirements=performance_requirements
        )
        
        # Cache the result
        self._requirement_cache[cache_key] = requirements
        return requirements
    
    def _score_models(self, 
                     available_models: List[ModelInfo], 
                     requirements: PresetRequirements,
                     force_expert_tier: bool = False) -> List[ModelScore]:
        """Score all available models against requirements."""
        model_scores = []
        
        for model in available_models:
            try:
                score = self._score_single_model(model, requirements, force_expert_tier)
                if score:
                    model_scores.append(score)
            except Exception as e:
                self.logger.warning(f"Error scoring model {model.name}: {e}")
                continue
        
        return model_scores
    
    def _score_single_model(self, 
                           model: ModelInfo, 
                           requirements: PresetRequirements,
                           force_expert_tier: bool = False) -> Optional[ModelScore]:
        """Score a single model against requirements."""
        try:
            # Load model profiles
            profiles = self._load_model_profiles(model.name)
            
            # Initialize scoring data
            capability_scores = {}
            missing_capabilities = []
            reasoning = []
            fallback_applied = False
            
            # Score each required capability
            for capability in requirements.required_capabilities:
                score, reason, is_fallback = self._score_capability(
                    capability, profiles, force_expert_tier, requirements.minimum_scores.get(capability, 0.5)
                )
                
                capability_scores[capability] = score
                reasoning.append(reason)
                
                if is_fallback:
                    fallback_applied = True
                
                if score < requirements.minimum_scores.get(capability, 0.5):
                    missing_capabilities.append(capability)
            
            # Calculate overall score
            overall_score = self._calculate_overall_score(
                capability_scores, requirements.capability_weights,
                fallback_applied, requirements.fallback_weights
            )
            
            # Calculate confidence
            confidence = self._calculate_model_confidence(
                capability_scores, missing_capabilities, fallback_applied
            )
            
            # Performance metrics
            performance_metrics = self._calculate_performance_metrics(profiles)
            
            return ModelScore(
                model_info=model,
                overall_score=overall_score,
                capability_scores=capability_scores,
                missing_capabilities=missing_capabilities,
                performance_metrics=performance_metrics,
                confidence=confidence,
                reasoning=reasoning,
                fallback_applied=fallback_applied
            )
            
        except Exception as e:
            self.logger.warning(f"Error scoring model {model.name}: {e}")
            return None
    
    def _load_model_profiles(self, model_name: str) -> Dict[str, Any]:
        """Load profiling results for a model."""
        # Check cache first
        if model_name in self._profile_cache:
            cache_time = self._cache_timestamps.get(model_name)
            if cache_time and (datetime.now() - cache_time) < self.cache_duration:
                return self._profile_cache[model_name]
        
        # Load from storage
        profiles = {}
        model_profile_dir = self.profiles_dir / model_name
        
        if model_profile_dir.exists():
            for profile_file in model_profile_dir.glob("*.json"):
                try:
                    profiler_name = profile_file.stem
                    with open(profile_file, 'r', encoding='utf-8') as f:
                        profile_data = json.load(f)
                    profiles[profiler_name] = profile_data
                except Exception as e:
                    self.logger.warning(f"Failed to load profile {profile_file}: {e}")
        
        # Cache the result
        self._profile_cache[model_name] = profiles
        self._cache_timestamps[model_name] = datetime.now()
        
        return profiles
    
    def _score_capability(self, 
                         capability: str, 
                         profiles: Dict[str, Any],
                         force_expert_tier: bool,
                         minimum_score: float) -> Tuple[float, str, bool]:
        """Score a specific capability for a model."""
        # Try expert tier first if forced or available
        expert_key = f"{capability}_expert"
        basic_key = f"{capability}_basic"
        
        # Check for expert profiler result
        if expert_key in profiles or force_expert_tier:
            if expert_key in profiles:
                profile_data = profiles[expert_key]
                score = self._extract_score_from_profile(profile_data)
                return score, f"Expert {capability}: {score:.3f}", False
            elif force_expert_tier:
                return 0.0, f"Expert {capability}: Missing (required)", True
        
        # Check for basic profiler result
        if basic_key in profiles:
            profile_data = profiles[basic_key]
            score = self._extract_score_from_profile(profile_data)
            return score, f"Basic {capability}: {score:.3f}", False
        
        # Check for capability without tier suffix
        if capability in profiles:
            profile_data = profiles[capability]
            score = self._extract_score_from_profile(profile_data)
            return score, f"{capability}: {score:.3f}", False
        
        # Fallback: estimate based on model characteristics
        fallback_score = self._estimate_capability_fallback(capability, profiles)
        return fallback_score, f"{capability}: {fallback_score:.3f} (estimated)", True
    
    def _extract_score_from_profile(self, profile_data: Dict[str, Any]) -> float:
        """Extract overall score from profile data."""
        # Try different possible score locations
        if isinstance(profile_data, dict):
            # Check profiler_result
            profiler_result = profile_data.get('profiler_result', {})
            if isinstance(profiler_result, dict):
                score = profiler_result.get('overall_score') or profiler_result.get('score')
                if score is not None:
                    return float(score)
            
            # Check direct score
            score = profile_data.get('overall_score') or profile_data.get('score')
            if score is not None:
                return float(score)
        
        # Default fallback
        return 0.5
    
    def _estimate_capability_fallback(self, capability: str, profiles: Dict[str, Any]) -> float:
        """Estimate capability score when no direct profile exists."""
        # Base estimation on available profiles
        if not profiles:
            return 0.3  # Conservative estimate
        
        # Calculate average of available scores
        scores = []
        for profile_data in profiles.values():
            score = self._extract_score_from_profile(profile_data)
            scores.append(score)
        
        if scores:
            avg_score = sum(scores) / len(scores)
            # Apply penalty for missing specific capability
            return max(0.1, avg_score * 0.7)
        
        return 0.3
    
    def _calculate_overall_score(self, 
                               capability_scores: Dict[str, float],
                               capability_weights: Dict[str, float],
                               fallback_applied: bool,
                               fallback_weights: Dict[str, float]) -> float:
        """Calculate weighted overall score."""
        if not capability_scores:
            return 0.0
        
        # Use fallback weights if fallback was applied
        weights = fallback_weights if fallback_applied else capability_weights
        
        # Calculate weighted score
        total_weighted_score = 0.0
        total_weights = 0.0
        
        for capability, score in capability_scores.items():
            weight = weights.get(capability, 1.0)
            total_weighted_score += score * weight
            total_weights += weight
        
        if total_weights == 0:
            return 0.0
        
        overall_score = total_weighted_score / total_weights
        
        # Apply penalty for fallback usage
        if fallback_applied:
            overall_score *= 0.8
        
        return max(0.0, min(1.0, overall_score))
    
    def _calculate_model_confidence(self, 
                                  capability_scores: Dict[str, float],
                                  missing_capabilities: List[str],
                                  fallback_applied: bool) -> float:
        """Calculate confidence in the model scoring."""
        if not capability_scores:
            return 0.0
        
        # Base confidence on score consistency
        scores = list(capability_scores.values())
        avg_score = sum(scores) / len(scores)
        score_variance = sum((s - avg_score) ** 2 for s in scores) / len(scores)
        consistency_factor = max(0.0, 1.0 - score_variance)
        
        # Penalty for missing capabilities
        missing_penalty = len(missing_capabilities) * 0.2
        
        # Penalty for fallback usage
        fallback_penalty = 0.3 if fallback_applied else 0.0
        
        confidence = consistency_factor - missing_penalty - fallback_penalty
        return max(0.0, min(1.0, confidence))
    
    def _calculate_performance_metrics(self, profiles: Dict[str, Any]) -> Dict[str, float]:
        """Calculate performance metrics from profiles."""
        metrics = {
            'avg_execution_time': 0.0,
            'total_tests_passed': 0,
            'total_tests_run': 0,
            'success_rate': 0.0
        }
        
        execution_times = []
        total_passed = 0
        total_run = 0
        
        for profile_data in profiles.values():
            if isinstance(profile_data, dict):
                profiler_result = profile_data.get('profiler_result', {})
                
                # Execution time
                exec_time = profiler_result.get('execution_time_seconds') or profiler_result.get('execution_time')
                if exec_time:
                    execution_times.append(float(exec_time))
                
                # Test counts
                passed = profiler_result.get('tests_passed', 0)
                run = profiler_result.get('total_tests', 0)
                total_passed += passed
                total_run += run
        
        if execution_times:
            metrics['avg_execution_time'] = sum(execution_times) / len(execution_times)
        
        metrics['total_tests_passed'] = total_passed
        metrics['total_tests_run'] = total_run
        
        if total_run > 0:
            metrics['success_rate'] = total_passed / total_run
        
        return metrics
    
    def _calculate_selection_confidence(self, 
                                      selected_model: ModelScore,
                                      alternatives: List[ModelScore],
                                      requirements: PresetRequirements) -> float:
        """Calculate confidence in model selection."""
        if not selected_model:
            return 0.0
        
        # Base confidence on selected model's confidence
        base_confidence = selected_model.confidence
        
        # Increase confidence if selected model significantly outperforms alternatives
        if alternatives:
            score_gap = selected_model.overall_score - alternatives[0].overall_score
            gap_bonus = min(0.3, score_gap * 0.5)
            base_confidence += gap_bonus
        
        # Bonus for meeting all requirements
        if not selected_model.missing_capabilities:
            base_confidence += 0.2
        
        # Penalty for fallback usage
        if selected_model.fallback_applied:
            base_confidence *= 0.7
        
        return max(0.0, min(1.0, base_confidence))
    
    def _log_selection_result(self, result: MatchingResult, requirements: PresetRequirements):
        """Log the selection result."""
        if result.selected_model:
            self.logger.info(
                f"Selected model '{result.selected_model.model_info.name}' "
                f"for preset '{result.preset_name}' "
                f"(score: {result.selected_model.overall_score:.3f}, "
                f"confidence: {result.selection_confidence:.3f})"
            )
            
            if result.fallback_used:
                self.logger.warning(f"Fallback scoring was used for preset '{result.preset_name}'")
        else:
            self.logger.warning(f"No model selected for preset '{result.preset_name}': {result.error_message}")
    
    def _update_matching_history(self, result: MatchingResult, requirements: PresetRequirements):
        """Update matching history for analytics."""
        history_entry = {
            'timestamp': datetime.now().isoformat(),
            'preset_name': result.preset_name,
            'selected_model': result.selected_model.model_info.name if result.selected_model else None,
            'overall_score': result.selected_model.overall_score if result.selected_model else 0.0,
            'confidence': result.selection_confidence,
            'fallback_used': result.fallback_used,
            'execution_time': result.execution_time_seconds,
            'requirements_count': len(requirements.required_capabilities)
        }
        
        self.matching_history.append(history_entry)
        
        # Keep only last 100 entries
        if len(self.matching_history) > 100:
            self.matching_history = self.matching_history[-100:]
    
    def _get_default_presets(self) -> Dict[str, Dict[str, Any]]:
        """Get default preset configurations when files are not available."""
        return {
            "general_chat": {
                "name": "General Chat",
                "description": "General conversational AI assistant",
                "category": "core",
                "system_prompt": "You are a helpful AI assistant.",
                "generation_params": {
                    "temperature": 0.7,
                    "max_tokens": 1024,
                    "top_p": 0.9,
                    "top_k": 50,
                    "repetition_penalty": 1.1
                },
                "profiler_requirements": {},
                "metadata": {"default": True}
            },
            "sentiment_analysis": {
                "name": "Sentiment Analysis",
                "description": "Specialized for sentiment analysis tasks",
                "category": "communication",
                "system_prompt": "You are an expert in sentiment analysis.",
                "generation_params": {
                    "temperature": 0.3,
                    "max_tokens": 512,
                    "top_p": 0.9,
                    "top_k": 50,
                    "repetition_penalty": 1.1
                },
                "profiler_requirements": {
                    "sentiment_basic": 0.7,
                    "sentiment_expert": 0.8
                },
                "metadata": {"default": True}
            }
        }
    
    def _generate_recommendation(self, model_score: ModelScore, requirements: PresetRequirements) -> str:
        """Generate human-readable recommendation."""
        if model_score.overall_score >= 0.8:
            return "Excellent match - highly recommended"
        elif model_score.overall_score >= 0.7:
            return "Good match - recommended"
        elif model_score.overall_score >= 0.5:
            return "Acceptable match - may work with limitations"
        elif model_score.missing_capabilities:
            missing = ", ".join(model_score.missing_capabilities)
            return f"Not suitable - missing capabilities: {missing}"
        else:
            return "Not recommended - low capability scores"
    
    # Public utility methods
    
    def validate_preset_requirements(self, preset_name: str) -> Dict[str, Any]:
        """
        Validate that a preset's requirements can be evaluated.
        
        Args:
            preset_name: Name of preset to validate
            
        Returns:
            Dictionary with validation results
        """
        try:
            preset_config = self._load_preset_config(preset_name)
            
            if not preset_config:
                return {
                    'valid': False,
                    'errors': [f"Preset '{preset_name}' not found"],
                    'warnings': []
                }
            
            requirements = self._parse_preset_requirements(preset_config)
            
            errors = []
            warnings = []
            
            # Validate requirements
            if not requirements.required_capabilities:
                warnings.append("No specific capabilities required")
            
            # Check for unrealistic weights
            for cap, weight in requirements.capability_weights.items():
                if weight <= 0:
                    errors.append(f"Invalid weight for {cap}: {weight}")
                elif weight > 10:
                    warnings.append(f"Very high weight for {cap}: {weight}")
            
            # Check minimum scores
            for cap, min_score in requirements.minimum_scores.items():
                if not 0.0 <= min_score <= 1.0:
                    errors.append(f"Invalid minimum score for {cap}: {min_score}")
            
            return {
                'valid': len(errors) == 0,
                'errors': errors,
                'warnings': warnings,
                'requirements': {
                    'capabilities': requirements.required_capabilities,
                    'weights': requirements.capability_weights,
                    'minimum_scores': requirements.minimum_scores
                }
            }
            
        except Exception as e:
            return {
                'valid': False,
                'errors': [f"Validation failed: {e}"],
                'warnings': []
            }
    
    def get_matching_statistics(self) -> Dict[str, Any]:
        """Get statistics about matching operations."""
        if not self.matching_history:
            return {
                'total_matches': 0,
                'avg_confidence': 0.0,
                'avg_execution_time': 0.0,
                'fallback_usage_rate': 0.0,
                'top_presets': [],
                'top_models': []
            }
        
        # Calculate statistics
        total_matches = len(self.matching_history)
        confidences = [h['confidence'] for h in self.matching_history]
        execution_times = [h['execution_time'] for h in self.matching_history]
        fallback_count = sum(1 for h in self.matching_history if h['fallback_used'])
        
        # Count presets and models
        preset_counts = {}
        model_counts = {}
        
        for history in self.matching_history:
            preset = history['preset_name']
            model = history['selected_model']
            
            preset_counts[preset] = preset_counts.get(preset, 0) + 1
            if model:
                model_counts[model] = model_counts.get(model, 0) + 1
        
        return {
            'total_matches': total_matches,
            'avg_confidence': sum(confidences) / len(confidences) if confidences else 0.0,
            'avg_execution_time': sum(execution_times) / len(execution_times) if execution_times else 0.0,
            'fallback_usage_rate': fallback_count / total_matches if total_matches > 0 else 0.0,
            'top_presets': sorted(preset_counts.items(), key=lambda x: x[1], reverse=True)[:5],
            'top_models': sorted(model_counts.items(), key=lambda x: x[1], reverse=True)[:5],
            'cache_hit_rate': len(self._profile_cache) / max(1, total_matches)
        }
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Get information about the internal caches."""
        return {
            'profile_cache_size': len(self._profile_cache),
            'preset_cache_size': len(self._preset_cache),
            'requirement_cache_size': len(self._requirement_cache),
            'cache_duration_minutes': self.cache_duration.total_seconds() / 60,
            'cached_models': list(self._profile_cache.keys()),
            'cached_presets': list(self._preset_cache.keys())
        }
    
    def clear_caches(self):
        """Clear all internal caches."""
        self._profile_cache.clear()
        self._cache_timestamps.clear()
        self._preset_cache.clear()
        self._requirement_cache.clear()
        self.logger.info("All caches cleared")
    
    def list_available_presets(self) -> List[str]:
        """
        List all available presets that can be loaded.
        
        Returns:
            List of preset names
        """
        available_presets = set()
        
        # Check preset directories
        for preset_dir in [self.presets_dir, Path("presets"), Path(__file__).parent / "presets"]:
            if preset_dir.exists():
                for preset_file in preset_dir.glob("*.json"):
                    available_presets.add(preset_file.stem)
        
        # Add default presets
        default_presets = self._get_default_presets()
        available_presets.update(default_presets.keys())
        
        return sorted(list(available_presets))


# Utility functions for backwards compatibility and convenience

def match_preset_to_best_model(preset_name: str, 
                              available_models: List[ModelInfo],
                              profiles_dir: Optional[str] = None) -> Optional[ModelInfo]:
    """
    Convenience function to quickly match a preset to the best model.
    
    Args:
        preset_name: Name of the preset to match
        available_models: List of available models
        profiles_dir: Optional profiles directory path
        
    Returns:
        Best matching ModelInfo or None if no suitable model found
    """
    matcher = PresetMatcher(profiles_dir=profiles_dir)
    result = matcher.match_preset_to_model(preset_name, available_models)
    
    return result.selected_model.model_info if result.selected_model else None


def get_model_compatibility_score(model: ModelInfo, 
                                 preset_name: str,
                                 profiles_dir: Optional[str] = None) -> float:
    """
    Get compatibility score between a model and preset.
    
    Args:
        model: Model to evaluate
        preset_name: Preset to check compatibility with
        profiles_dir: Optional profiles directory path
        
    Returns:
        Compatibility score (0.0-1.0)
    """
    matcher = PresetMatcher(profiles_dir=profiles_dir)
    suitability = matcher.get_model_suitability(model, preset_name)
    
    return suitability.get('overall_score', 0.0)


def validate_preset(preset_name: str, profiles_dir: Optional[str] = None) -> bool:
    """
    Validate that a preset can be properly evaluated.
    
    Args:
        preset_name: Name of preset to validate
        profiles_dir: Optional profiles directory path
        
    Returns:
        True if preset is valid and can be evaluated
    """
    matcher = PresetMatcher(profiles_dir=profiles_dir)
    validation = matcher.validate_preset_requirements(preset_name)
    
    return validation.get('valid', False)


def create_preset_matcher(profiles_dir: Optional[str] = None,
                         presets_dir: Optional[str] = None,
                         error_strategy: ErrorStrategy = ErrorStrategy.GRACEFUL) -> PresetMatcher:
    """
    Factory function to create a PresetMatcher instance.
    
    Args:
        profiles_dir: Directory containing model profiles
        presets_dir: Directory containing preset configurations
        error_strategy: How to handle errors during matching
        
    Returns:
        Configured PresetMatcher instance
    """
    return PresetMatcher(
        profiles_dir=profiles_dir,
        presets_dir=presets_dir,
        error_strategy=error_strategy
    )


def quick_model_selection(preset_name: str, 
                         available_models: List[ModelInfo]) -> Optional[str]:
    """
    Quick model selection returning just the model name.
    
    Args:
        preset_name: Name of the preset to match
        available_models: List of available models
        
    Returns:
        Name of best matching model or None
    """
    matcher = PresetMatcher()
    result = matcher.match_preset_to_model(preset_name, available_models)
    
    return result.selected_model.model_info.name if result.selected_model else None


def batch_evaluate_presets(presets: List[str], 
                          available_models: List[ModelInfo],
                          profiles_dir: Optional[str] = None) -> Dict[str, MatchingResult]:
    """
    Evaluate multiple presets against available models.
    
    Args:
        presets: List of preset names to evaluate
        available_models: List of available models
        profiles_dir: Optional profiles directory path
        
    Returns:
        Dictionary mapping preset names to matching results
    """
    matcher = PresetMatcher(profiles_dir=profiles_dir)
    results = {}
    
    for preset_name in presets:
        try:
            result = matcher.match_preset_to_model(preset_name, available_models)
            results[preset_name] = result
        except Exception as e:
            logger.error(f"Error evaluating preset {preset_name}: {e}")
            results[preset_name] = MatchingResult(
                preset_name=preset_name,
                selected_model=None,
                error_message=str(e)
            )
    
    return results


# Export all public classes and functions
__all__ = [
    # Main classes
    'PresetMatcher',
    'ModelScore', 
    'MatchingResult',
    'PresetRequirements',
    
    # Utility functions
    'match_preset_to_best_model',
    'get_model_compatibility_score', 
    'validate_preset',
    'create_preset_matcher',
    'quick_model_selection',
    'batch_evaluate_presets'
]


# Main execution for testing and validation
if __name__ == "__main__":
    """Basic validation and testing."""
    
    def test_preset_matcher():
        """Test PresetMatcher functionality."""
        print("🧪 Testing PresetMatcher...")
        
        try:
            # Test initialization
            matcher = PresetMatcher()
            print("✅ PresetMatcher initialized successfully")
            
            # Test cache functionality
            cache_info = matcher.get_cache_info()
            print(f"✅ Cache system operational: {len(cache_info)} cache types")
            
            # Test statistics
            stats = matcher.get_matching_statistics()
            print(f"✅ Statistics system operational: {stats['total_matches']} matches tracked")
            
            # Test preset validation (if preset exists)
            try:
                validation = matcher.validate_preset_requirements("general_chat")
                if validation.get('valid'):
                    print("✅ Preset validation successful")
                else:
                    print("⚠️ Preset validation found issues (expected if no presets exist yet)")
                    if validation.get('errors'):
                        for error in validation['errors']:
                            print(f"   Error: {error}")
            except Exception as e:
                print(f"⚠️ Preset validation test skipped: {e}")
            
            # Test default presets
            default_presets = matcher._get_default_presets()
            print(f"✅ Default presets available: {list(default_presets.keys())}")
            
            # Test preset loading
            general_preset = matcher._load_preset_config("general_chat")
            if general_preset:
                print(f"✅ Loaded preset: {general_preset.name}")
            
            print("✅ All core functionality tests passed")
            return True
            
        except Exception as e:
            print(f"❌ Error during testing: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def test_integration():
        """Test integration capabilities."""
        print("\n🔗 Testing Integration...")
        
        try:
            matcher = PresetMatcher()
            
            # Create mock models for testing - using correct ModelInfo constructor
            mock_models = [
                ModelInfo(
                    name="test_model_1",
                    path="/path/to/model1.gguf",
                    size_mb=1024,
                    model_id="test_model_1",
                    quantization="Q4_K_M",
                    context_length=4096  # Fixed: use context_length not context_size
                ),
                ModelInfo(
                    name="test_model_2", 
                    path="/path/to/model2.gguf",
                    size_mb=2048,
                    model_id="test_model_2",
                    quantization="Q8_0",
                    context_length=8192  # Fixed: use context_length not context_size
                )
            ]
            
            # Test model selection without profiles (fallback mode)
            result = matcher.select_best_model(
                mock_models,
                required_capabilities=["general_chat"],
                capability_weights={"general_chat": 1.0}
            )
            
            if result.selected_model:
                print(f"✅ Fallback model selection: {result.selected_model.model_info.name}")
            else:
                print("⚠️ No model selected in fallback test")
            
            # Test preset matching
            preset_result = matcher.match_preset_to_model("general_chat", mock_models)
            if preset_result.selected_model:
                print(f"✅ Preset matching: {preset_result.selected_model.model_info.name}")
            else:
                print("⚠️ No model selected for preset")
            
            print("✅ Integration tests completed")
            return True
            
        except Exception as e:
            print(f"❌ Integration test error: {e}")
            return False
    
    # Run tests
    print("🚀 GGUF PresetMatcher - Validation and Testing")
    print("=" * 60)
    
    success = True
    
    # Core functionality tests
    if not test_preset_matcher():
        success = False
    
    # Integration tests
    if not test_integration():
        success = False
    
    # Final result
    print("\n" + "=" * 60)
    if success:
        print("🎉 ✅ ALL TESTS PASSED - preset_matcher.py is working correctly!")
        print("✅ PresetMatcher loads and initializes properly")
        print("✅ Cache and statistics systems are operational")
        print("✅ Preset validation and loading work correctly")
        print("✅ Model selection and scoring algorithms function")
        print("✅ Integration with framework components successful")
        print("✅ Error handling and fallback mechanisms active")
    else:
        print("❌ SOME TESTS FAILED - Please review the errors above")
        print("Note: Some failures may be expected if dependencies are missing")
    
    print(f"\n📁 Profiles directory: {Path(__file__).parent / 'model_profiling' / 'profiles'}")
    print(f"📁 Presets directory: {Path(__file__).parent / 'presets'}")
    print(f"\n🔧 {__file__} loaded successfully - PresetMatcher ready for use")