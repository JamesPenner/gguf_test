"""
types.py - Core Type Definitions for GGUF Framework (UPDATED)

Part of the GGUF Framework project.
Implements core data structures following the tiered profiling and preset-driven architecture.

Key Features:
- Comprehensive type definitions for all framework components
- Standardized response and result structures
- Model metadata and profiling result types
- Configuration and preset data structures

MAJOR UPDATES:
- Added BaseTaskMetrics for standardized profiler metrics
- Fixed class ordering to prevent forward reference errors
- Enhanced ProfilerResult to use BaseTaskMetrics
- Improved validation and error handling
- Added comprehensive type safety

Integration:
- Used by all framework components for type safety
- Provides consistent interfaces across modules
- Supports tiered profiling architecture

Author: GGUF Framework Project
Version: 2.0.0 (MAJOR UPDATE)
"""

import logging
from typing import Dict, List, Optional, Any, Union, Callable, Protocol
from dataclasses import dataclass, field
from pathlib import Path
import json
import time
from datetime import datetime
from enum import Enum

import sys
sys.path.insert(0, "O:/SPPE/Analytics/Scripts")
import setup_paths
from llm.gguf.exceptions import ErrorStrategy

logger = logging.getLogger(__name__)


class ProfilerTier(Enum):
    """Profiler tier levels for model evaluation."""
    BASIC = "basic"        # Initial screening profiler
    EXPERT = "expert"      # Detailed evaluation profiler


class ModelStatus(Enum):
    """Model validation and loading status."""
    VALID = "valid"
    INVALID = "invalid"
    LOADING = "loading"
    ERROR = "error"


class PresetType(Enum):
    """Types of conversation presets."""
    CODING = "coding"
    CREATIVE = "creative"
    ANALYTICAL = "analytical"
    CONVERSATIONAL = "conversational"
    CUSTOM = "custom"


@dataclass
class ModelInfo:
    """Information about a GGUF model file.
    
    Attributes:
        name: Human-readable model name
        path: Path to the model file
        size_mb: Model file size in megabytes
        model_id: Unique identifier for the model
        is_valid: Whether the model loaded successfully
        architecture: Model architecture (e.g., 'llama', 'mistral')
        quantization: Quantization method (e.g., 'Q4_0', 'Q8_0')
        parameters: Number of parameters in billions
        context_length: Maximum context length
        metadata: Additional model metadata
        status: Current model status
    
    Example:
        >>> model_info = ModelInfo(
        ...     name="Llama-2-7B-Chat",
        ...     path="/models/llama-2-7b-chat.Q4_0.gguf",
        ...     size_mb=3800.0,
        ...     model_id="llama2-7b-chat-q4",
        ...     architecture="llama",
        ...     quantization="Q4_0"
        ... )
    """
    name: str
    path: str
    size_mb: float
    model_id: str
    is_valid: bool = True
    architecture: Optional[str] = None
    quantization: Optional[str] = None
    parameters: Optional[float] = None
    context_length: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    status: ModelStatus = ModelStatus.VALID
    
    def __post_init__(self):
        """Validate model info after initialization."""
        if self.size_mb < 0:
            logger.warning(f"Invalid model size: {self.size_mb} MB")
            self.is_valid = False
            self.status = ModelStatus.INVALID
            
        if not Path(self.path).exists():
            logger.warning(f"Model file not found: {self.path}")
            self.is_valid = False
            self.status = ModelStatus.INVALID
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'name': self.name,
            'path': self.path,
            'size_mb': self.size_mb,
            'model_id': self.model_id,
            'is_valid': self.is_valid,
            'architecture': self.architecture,
            'quantization': self.quantization,
            'parameters': self.parameters,
            'context_length': self.context_length,
            'metadata': self.metadata,
            'status': self.status.value if isinstance(self.status, ModelStatus) else self.status
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ModelInfo':
        """Create ModelInfo from dictionary."""
        # Handle status enum conversion
        status = data.get('status', ModelStatus.VALID)
        if isinstance(status, str):
            try:
                status = ModelStatus(status)
            except ValueError:
                status = ModelStatus.VALID
        
        return cls(
            name=data['name'],
            path=data['path'],
            size_mb=data['size_mb'],
            model_id=data['model_id'],
            is_valid=data.get('is_valid', True),
            architecture=data.get('architecture'),
            quantization=data.get('quantization'),
            parameters=data.get('parameters'),
            context_length=data.get('context_length'),
            metadata=data.get('metadata', {}),
            status=status
        )


@dataclass
class BaseTaskMetrics:
    """Standardized metrics for all profiler tasks.
    
    This class provides consistent measurement across all profiler types,
    enabling comparison and aggregation of results from different profilers.
    
    Attributes:
        success_rate: Percentage of tests that completed successfully (0.0-1.0)
        response_time_ms: Average response time in milliseconds
        error_rate: Percentage of tests that failed (0.0-1.0)
        quality_score: Average quality score across successful tests (0.0-1.0)
        consistency_score: Measure of response consistency across runs (0.0-1.0)
        total_tests: Total number of tests executed
        execution_time_seconds: Total execution time for all tests
        supports_capability: Whether the model demonstrates the tested capability
        
    Example:
        >>> metrics = BaseTaskMetrics(
        ...     success_rate=0.85,
        ...     response_time_ms=1200.0,
        ...     quality_score=0.78
        ... )
    """
    success_rate: float = 0.0
    response_time_ms: float = 0.0
    error_rate: float = 0.0
    quality_score: float = 0.0
    consistency_score: float = 0.0
    total_tests: int = 0
    execution_time_seconds: float = 0.0
    supports_capability: bool = False
    
    # Capability-specific metrics (can be extended by subclasses)
    supports_sentiment_analysis: bool = False
    supports_json: bool = False
    supports_streaming: bool = False
    supports_commands: bool = False
    
    # Performance metrics
    memory_usage_mb: float = 0.0
    cpu_usage_percent: float = 0.0
    
    # Additional context
    failure_modes: List[str] = field(default_factory=list)
    
    def __post_init__(self):
        """Validate metrics after initialization."""
        # Ensure rates are in valid range
        self.success_rate = max(0.0, min(1.0, self.success_rate))
        self.error_rate = max(0.0, min(1.0, self.error_rate))
        self.quality_score = max(0.0, min(1.0, self.quality_score))
        self.consistency_score = max(0.0, min(1.0, self.consistency_score))
        
        # Ensure times are non-negative
        self.response_time_ms = max(0.0, self.response_time_ms)
        self.execution_time_seconds = max(0.0, self.execution_time_seconds)
        self.memory_usage_mb = max(0.0, self.memory_usage_mb)
        self.cpu_usage_percent = max(0.0, min(100.0, self.cpu_usage_percent))
        
        # Ensure test count is non-negative
        self.total_tests = max(0, self.total_tests)
        
        # Auto-calculate error_rate if not set and success_rate is available
        if self.error_rate == 0.0 and self.success_rate > 0.0:
            self.error_rate = 1.0 - self.success_rate
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary for serialization."""
        return {
            'success_rate': self.success_rate,
            'response_time_ms': self.response_time_ms,
            'error_rate': self.error_rate,
            'quality_score': self.quality_score,
            'consistency_score': self.consistency_score,
            'total_tests': self.total_tests,
            'execution_time_seconds': self.execution_time_seconds,
            'supports_capability': self.supports_capability,
            'supports_sentiment_analysis': self.supports_sentiment_analysis,
            'supports_json': self.supports_json,
            'supports_streaming': self.supports_streaming,
            'supports_commands': self.supports_commands,
            'memory_usage_mb': self.memory_usage_mb,
            'cpu_usage_percent': self.cpu_usage_percent,
            'failure_modes': self.failure_modes.copy()
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'BaseTaskMetrics':
        """Create metrics from dictionary."""
        return cls(
            success_rate=data.get('success_rate', 0.0),
            response_time_ms=data.get('response_time_ms', 0.0),
            error_rate=data.get('error_rate', 0.0),
            quality_score=data.get('quality_score', 0.0),
            consistency_score=data.get('consistency_score', 0.0),
            total_tests=data.get('total_tests', 0),
            execution_time_seconds=data.get('execution_time_seconds', 0.0),
            supports_capability=data.get('supports_capability', False),
            supports_sentiment_analysis=data.get('supports_sentiment_analysis', False),
            supports_json=data.get('supports_json', False),
            supports_streaming=data.get('supports_streaming', False),
            supports_commands=data.get('supports_commands', False),
            memory_usage_mb=data.get('memory_usage_mb', 0.0),
            cpu_usage_percent=data.get('cpu_usage_percent', 0.0),
            failure_modes=data.get('failure_modes', []).copy()
        )
    
    def calculate_overall_score(self) -> float:
        """Calculate a composite overall score from all metrics.
        
        Returns:
            Overall score (0.0-1.0) combining all metrics
        """
        # Weight different aspects
        score = (
            self.success_rate * 0.4 +           # 40% - Success rate is most important
            self.quality_score * 0.3 +          # 30% - Quality of successful responses
            self.consistency_score * 0.2 +      # 20% - Consistency across runs
            (1.0 - self.error_rate) * 0.1       # 10% - Error resistance
        )
        
        return max(0.0, min(1.0, score))
    
    def is_passing(self, threshold: float = 0.7) -> bool:
        """Check if metrics meet a passing threshold.
        
        Args:
            threshold: Minimum score required to pass (default 0.7)
            
        Returns:
            True if the overall score meets the threshold
        """
        return self.calculate_overall_score() >= threshold
    
    def get_performance_summary(self) -> str:
        """Get a human-readable summary of performance."""
        overall = self.calculate_overall_score()
        
        summary_parts = [
            f"Overall Score: {overall:.1%}",
            f"Success Rate: {self.success_rate:.1%}",
            f"Quality Score: {self.quality_score:.1%}",
            f"Response Time: {self.response_time_ms:.0f}ms"
        ]
        
        if self.total_tests > 0:
            summary_parts.append(f"Tests: {self.total_tests}")
        
        return " | ".join(summary_parts)
    
    def merge_with(self, other: 'BaseTaskMetrics') -> 'BaseTaskMetrics':
        """Merge this metrics with another metrics object.
        
        Args:
            other: Another BaseTaskMetrics to merge with
            
        Returns:
            New BaseTaskMetrics with combined data
        """
        if not isinstance(other, BaseTaskMetrics):
            raise ValueError("Can only merge with another BaseTaskMetrics object")
        
        total_tests = self.total_tests + other.total_tests
        if total_tests == 0:
            return BaseTaskMetrics()
        
        # Weighted averages based on test counts
        self_weight = self.total_tests / total_tests
        other_weight = other.total_tests / total_tests
        
        return BaseTaskMetrics(
            success_rate=(self.success_rate * self_weight + other.success_rate * other_weight),
            response_time_ms=(self.response_time_ms * self_weight + other.response_time_ms * other_weight),
            error_rate=(self.error_rate * self_weight + other.error_rate * other_weight),
            quality_score=(self.quality_score * self_weight + other.quality_score * other_weight),
            consistency_score=(self.consistency_score * self_weight + other.consistency_score * other_weight),
            total_tests=total_tests,
            execution_time_seconds=self.execution_time_seconds + other.execution_time_seconds,
            supports_capability=self.supports_capability or other.supports_capability,
            supports_sentiment_analysis=self.supports_sentiment_analysis or other.supports_sentiment_analysis,
            supports_json=self.supports_json or other.supports_json,
            supports_streaming=self.supports_streaming or other.supports_streaming,
            supports_commands=self.supports_commands or other.supports_commands,
            memory_usage_mb=max(self.memory_usage_mb, other.memory_usage_mb),
            cpu_usage_percent=max(self.cpu_usage_percent, other.cpu_usage_percent),
            failure_modes=list(set(self.failure_modes + other.failure_modes))
        )


@dataclass
class ProfilerResult:
    """Result from a model profiler evaluation.
    
    Attributes:
        profiler_name: Name of the profiler that generated this result
        metrics: Standardized metrics for the profiler result
        tier: Profiler tier that generated this result
        success: Whether the profiler completed successfully
        test_results: Detailed test results from the profiler
        error_message: Error message if profiler failed
        metadata: Additional profiler-specific data
        timestamp: When the profiler was run
    
    Example:
        >>> result = ProfilerResult(
        ...     profiler_name="sentiment_basic",
        ...     metrics=BaseTaskMetrics(success_rate=0.85, quality_score=0.78),
        ...     tier=ProfilerTier.BASIC,
        ...     success=True
        ... )
    """
    profiler_name: str
    metrics: BaseTaskMetrics
    tier: ProfilerTier
    success: bool
    test_results: Optional[List[Dict[str, Any]]] = None
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    
    # Computed properties for backward compatibility
    @property
    def score(self) -> float:
        """Overall score for backward compatibility."""
        return self.metrics.calculate_overall_score()
    
    @property
    def execution_time(self) -> float:
        """Execution time for backward compatibility."""
        return self.metrics.execution_time_seconds
    
    def __post_init__(self):
        """Validate profiler result after initialization."""
        if not isinstance(self.metrics, BaseTaskMetrics):
            # Convert legacy data if needed
            logger.warning(f"ProfilerResult {self.profiler_name} missing BaseTaskMetrics, creating empty metrics")
            self.metrics = BaseTaskMetrics()
            
        # Ensure success aligns with metrics
        if self.success and self.metrics.success_rate == 0.0:
            logger.warning(f"ProfilerResult {self.profiler_name} marked as success but has 0% success rate")
            self.success = False
        elif not self.success and self.metrics.success_rate > 0.0:
            logger.warning(f"ProfilerResult {self.profiler_name} marked as failed but has {self.metrics.success_rate:.1%} success rate")
            self.metrics.success_rate = 0.0
            self.metrics.error_rate = 1.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'profiler_name': self.profiler_name,
            'metrics': self.metrics.to_dict(),
            'tier': self.tier.value if isinstance(self.tier, ProfilerTier) else self.tier,
            'success': self.success,
            'test_results': self.test_results.copy() if self.test_results else None,
            'error_message': self.error_message,
            'metadata': self.metadata.copy(),
            'timestamp': self.timestamp.isoformat() if isinstance(self.timestamp, datetime) else self.timestamp
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ProfilerResult':
        """Create ProfilerResult from dictionary."""
        # Handle tier enum conversion
        tier = data.get('tier', ProfilerTier.BASIC)
        if isinstance(tier, str):
            try:
                tier = ProfilerTier(tier)
            except ValueError:
                tier = ProfilerTier.BASIC
        
        # Handle metrics conversion
        metrics_data = data.get('metrics', {})
        if isinstance(metrics_data, dict):
            metrics = BaseTaskMetrics.from_dict(metrics_data)
        elif isinstance(metrics_data, BaseTaskMetrics):
            metrics = metrics_data
        else:
            metrics = BaseTaskMetrics()
        
        # Handle timestamp conversion
        timestamp = data.get('timestamp')
        if isinstance(timestamp, str):
            try:
                timestamp = datetime.fromisoformat(timestamp)
            except ValueError:
                timestamp = datetime.now()
        elif not isinstance(timestamp, datetime):
            timestamp = datetime.now()
        
        return cls(
            profiler_name=data['profiler_name'],
            metrics=metrics,
            tier=tier,
            success=data.get('success', False),
            test_results=data.get('test_results'),
            error_message=data.get('error_message'),
            metadata=data.get('metadata', {}),
            timestamp=timestamp
        )


@dataclass
class GGUFResponse:
    """Response from a GGUF model interaction.
    
    Attributes:
        content: The model's response text
        success: Whether the response was generated successfully
        model_info: Information about the model that generated the response (optional)
        response_time: Time taken to generate the response in seconds
        execution_time: Alias for response_time (for backward compatibility)
        error_message: Error message if response generation failed
        model_used: Name/path of the model used (optional)
        preset_used: Name of the preset used (optional)
        token_count: Number of tokens in the response
        prompt_tokens: Number of tokens in the input prompt
        stop_reason: Reason the generation stopped
        metadata: Additional response metadata
        timestamp: When the response was generated
    
    Example:
        >>> response = GGUFResponse(
        ...     content="Hello! How can I help you today?",
        ...     success=True,
        ...     response_time=1.2
        ... )
    """
    content: str = ""
    success: bool = True
    model_info: Optional[ModelInfo] = None
    response_time: float = 0.0
    execution_time: Optional[float] = None  # Alias for response_time
    error_message: Optional[str] = None
    model_used: Optional[str] = None
    preset_used: Optional[str] = None
    token_count: Optional[int] = None
    prompt_tokens: Optional[int] = None
    stop_reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    
    def __post_init__(self):
        """Validate response after initialization."""
        # Sync execution_time with response_time if not provided
        if self.execution_time is None:
            self.execution_time = self.response_time
        elif self.response_time == 0.0 and self.execution_time and self.execution_time > 0:
            self.response_time = self.execution_time
            
        if self.response_time < 0:
            logger.warning(f"Invalid response time: {self.response_time}")
            self.response_time = 0.0
            
        # Set model_used from model_info if available
        if self.model_info and not self.model_used:
            self.model_used = self.model_info.name


@dataclass
class PresetConfig:
    """Configuration for a conversation preset.
    
    Attributes:
        name: Name of the preset
        preset_type: Type of preset (coding, creative, etc.)
        description: Description of the preset's purpose
        system_prompt: System prompt for the preset
        temperature: Sampling temperature (0.0-1.0)
        max_tokens: Maximum tokens to generate
        top_p: Top-p sampling parameter
        top_k: Top-k sampling parameter
        repeat_penalty: Repetition penalty
        required_capabilities: Model capabilities required for this preset
        profiler_weights: Weights for different profiler types
        metadata: Additional preset-specific configuration
    
    Example:
        >>> preset = PresetConfig(
        ...     name="Python Coding Assistant",
        ...     preset_type=PresetType.CODING,
        ...     system_prompt="You are a helpful Python coding assistant.",
        ...     temperature=0.1,
        ...     required_capabilities=["code_generation", "debugging"]
        ... )
    """
    name: str
    preset_type: PresetType
    description: str
    system_prompt: str
    temperature: float = 0.7
    max_tokens: int = 1024
    top_p: float = 0.9
    top_k: int = 50
    repeat_penalty: float = 1.1
    required_capabilities: List[str] = field(default_factory=list)
    profiler_weights: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Validate preset configuration after initialization."""
        if not 0.0 <= self.temperature <= 1.0:
            logger.warning(f"Temperature {self.temperature} outside valid range [0.0, 1.0]")
            self.temperature = max(0.0, min(1.0, self.temperature))
            
        if not 0.0 <= self.top_p <= 1.0:
            logger.warning(f"Top-p {self.top_p} outside valid range [0.0, 1.0]")
            self.top_p = max(0.0, min(1.0, self.top_p))
            
        if self.max_tokens <= 0:
            logger.warning(f"Invalid max_tokens: {self.max_tokens}")
            self.max_tokens = 1024


@dataclass
class ChatRequest:
    """Request for a chat interaction.
    
    Attributes:
        message: User's message
        preset: Preset configuration to use
        model_id: Specific model to use (optional)
        conversation_history: Previous messages in the conversation
        metadata: Additional request metadata
        timestamp: When the request was made
    """
    message: str
    preset: Optional[PresetConfig] = None
    model_id: Optional[str] = None
    conversation_history: List[Dict[str, str]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class ModelProfile:
    """Complete profile of a model's capabilities.
    
    Attributes:
        model_info: Basic model information
        profiler_results: Results from all profilers
        overall_score: Aggregate score across all profilers
        capabilities: List of detected capabilities
        best_presets: Presets this model excels at
        last_updated: When the profile was last updated
        version: Profile version for compatibility
    """
    model_info: ModelInfo
    profiler_results: Dict[str, ProfilerResult] = field(default_factory=dict)
    overall_score: float = 0.0
    capabilities: List[str] = field(default_factory=list)
    best_presets: List[str] = field(default_factory=list)
    last_updated: datetime = field(default_factory=datetime.now)
    version: str = "2.0.0"
    
    def add_profiler_result(self, result: ProfilerResult) -> None:
        """Add a profiler result to the profile.
        
        Args:
            result: The profiler result to add
        """
        self.profiler_results[result.profiler_name] = result
        self.last_updated = datetime.now()
        logger.debug(f"Added profiler result: {result.profiler_name} -> {result.score}")
    
    def calculate_overall_score(self, weights: Optional[Dict[str, float]] = None) -> float:
        """Calculate the overall model score.
        
        Args:
            weights: Optional weights for different profilers
            
        Returns:
            Overall score (0.0-1.0)
        """
        if not self.profiler_results:
            return 0.0
            
        if weights is None:
            weights = {}
            
        total_score = 0.0
        total_weight = 0.0
        
        for profiler_name, result in self.profiler_results.items():
            if result.success:
                weight = weights.get(profiler_name, 1.0)
                total_score += result.score * weight
                total_weight += weight
                
        if total_weight > 0:
            self.overall_score = total_score / total_weight
        else:
            self.overall_score = 0.0
            
        return self.overall_score


class ProfilerProtocol(Protocol):
    """Protocol for profiler implementations."""
    
    def profile_model(self, model_info: ModelInfo, **kwargs) -> ProfilerResult:
        """Profile a model and return results.
        
        Args:
            model_info: Information about the model to profile
            **kwargs: Additional profiler-specific arguments
            
        Returns:
            ProfilerResult with evaluation metrics
        """
        ...
    
    def get_tier(self) -> ProfilerTier:
        """Get the profiler tier.
        
        Returns:
            ProfilerTier indicating the profiler level
        """
        ...


class ModelSelectorProtocol(Protocol):
    """Protocol for model selector implementations."""
    
    def select_model(self, request: ChatRequest, available_models: List[ModelProfile]) -> Optional[ModelProfile]:
        """Select the best model for a request.
        
        Args:
            request: The chat request
            available_models: List of available model profiles
            
        Returns:
            Selected model profile or None if no suitable model found
        """
        ...


@dataclass
class FrameworkConfig:
    """Configuration for the GGUF Framework.
    
    Attributes:
        models_directory: Directory containing GGUF model files
        profiles_directory: Directory for storing model profiles
        presets_directory: Directory containing preset configurations
        cache_directory: Directory for caching results
        error_strategy: Default error handling strategy
        profiler_timeout: Timeout for profiler operations in seconds
        max_concurrent_profiles: Maximum concurrent profiling operations
        auto_profile_new_models: Whether to automatically profile new models
        profile_cache_ttl: Time-to-live for profile cache in seconds
        logging_level: Logging level for the framework
        metadata: Additional framework configuration
    """
    models_directory: str = "models"
    profiles_directory: str = "profiles"
    presets_directory: str = "presets"
    cache_directory: str = "cache"
    error_strategy: ErrorStrategy = ErrorStrategy.GRACEFUL
    profiler_timeout: float = 300.0
    max_concurrent_profiles: int = 3
    auto_profile_new_models: bool = True
    profile_cache_ttl: int = 86400  # 24 hours
    logging_level: str = "INFO"
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Validate framework configuration after initialization."""
        if self.profiler_timeout <= 0:
            logger.warning(f"Invalid profiler timeout: {self.profiler_timeout}")
            self.profiler_timeout = 300.0
            
        if self.max_concurrent_profiles <= 0:
            logger.warning(f"Invalid max concurrent profiles: {self.max_concurrent_profiles}")
            self.max_concurrent_profiles = 3
            
        if self.profile_cache_ttl <= 0:
            logger.warning(f"Invalid profile cache TTL: {self.profile_cache_ttl}")
            self.profile_cache_ttl = 86400


# Type aliases for common use cases
ProfilerResultDict = Dict[str, ProfilerResult]
ModelProfileDict = Dict[str, ModelProfile]
PresetConfigDict = Dict[str, PresetConfig]
ChatHistory = List[Dict[str, str]]
ModelCapabilities = List[str]
ProfilerWeights = Dict[str, float]

# Callback types
ProfilerCallback = Callable[[ProfilerResult], None]
ModelLoadCallback = Callable[[ModelInfo], None]
ErrorCallback = Callable[[Exception, str], None]