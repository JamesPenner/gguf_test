"""
base_profiler.py - Abstract Base Class for GGUF Profiling Framework

Part of the GGUF Framework project.
Implements the abstract base class for all profilers following the tiered profiling architecture.

Key Features:
- Abstract interface for basic and expert profilers
- Comprehensive test execution and analysis framework
- Integration with unified discovery system
- Quality scoring and advancement logic
- Performance monitoring and error handling
- Standardized ProfilerResult creation

Architecture:
- Two-tier system: Basic (screening) and Expert (detailed analysis) profilers
- Automatic advancement: Basic profilers with score ≥ 0.7 trigger expert profilers
- Framework interface validation for robust integration
- Comprehensive test case management with multiple profiling modes

Integration:
- Used by ProfilerCoordinator for profiler orchestration
- Discovered via enhanced profiler registry
- Works with existing GGUF framework components
- Follows standard error handling patterns

Author: GGUF Framework Project
Version: 1.0.0
"""

import time
import logging
import json
import re
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Union, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path

# Add project paths 
import sys
sys.path.insert(0, "O:/SPPE/Analytics/Scripts")
import setup_paths

# Project imports (absolute, rooted in llm)
from llm.gguf.gguf_types import GGUFResponse, ModelInfo, ProfilerResult
from llm.gguf.exceptions import GGUFError, handle_error, ErrorStrategy
from llm.gguf.utils import validate_json_file, ensure_directory_exists, format_execution_time

logger = logging.getLogger(__name__)


class ProfilingMode(Enum):
    """Profiling execution modes with different thoroughness levels."""
    QUICK = "quick"                 # Minimal tests for basic assessment (2-3 tests)
    FULL = "full"                   # Complete standard test suite (4-6 tests) 
    COMPREHENSIVE = "comprehensive" # Extended tests with edge cases (6+ tests)


class ProfilerTier(Enum):
    """Profiler tier levels for the two-tiered architecture."""
    BASIC = "basic"     # Initial screening profiler (15-30 seconds)
    EXPERT = "expert"   # Detailed analysis profiler (2-5 minutes)


@dataclass
class ProfilerTestCase:
    """Individual test case configuration."""
    name: str
    prompt: str
    expected_output: Any
    timeout_seconds: float = 30.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Validate test case after initialization."""
        if not self.name or not self.prompt:
            raise ValueError("Test case must have name and prompt")
        if self.timeout_seconds <= 0:
            self.timeout_seconds = 30.0


@dataclass
class ProfilerTestResult:
    """Individual test case execution result."""
    test_name: str
    success: bool
    response_time_ms: float
    quality_score: float
    expected_output: Any
    actual_output: str
    error_message: Optional[str] = None
    analysis_data: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    
    def __post_init__(self):
        """Validate test result after initialization."""
        if not 0.0 <= self.quality_score <= 1.0:
            logger.warning(f"Score {self.quality_score} outside valid range [0.0, 1.0]")
            self.quality_score = max(0.0, min(1.0, self.quality_score))


class BaseProfiler(ABC):
    """
    Abstract base class for all GGUF model profilers.
    
    This class defines the standardized interface that all profilers must implement,
    whether they are basic (screening) or expert (detailed analysis) profilers.
    
    Key Features:
    - Abstract interface ensuring consistency across all profilers
    - Built-in test execution and scoring framework
    - Performance monitoring and error handling
    - Framework interface validation
    - Standardized ProfilerResult creation
    
    Architecture Integration:
    - Used by ProfilerCoordinator for orchestrated profiling
    - Discovered automatically via profiler registry
    - Integrates with existing storage and error handling systems
    
    Example Usage:
        >>> class MyProfiler(BaseProfiler):
        ...     @property
        ...     def profiler_name(self) -> str:
        ...         return "my_basic_profiler"
        ...     
        ...     @property
        ...     def profiler_tier(self) -> ProfilerTier:
        ...         return ProfilerTier.BASIC
        ...     
        ...     def get_test_cases(self, mode: ProfilingMode) -> List[ProfilerTestCase]:
        ...         return [ProfilerTestCase("test1", "prompt", "expected")]
        ...     
        ...     def profile_model(self, framework) -> ProfilerResult:
        ...         # Implementation here
        ...         pass
    """
    
    def __init__(self, 
                 timeout_seconds: float = 30.0,
                 advancement_threshold: float = 0.7,
                 error_strategy: ErrorStrategy = ErrorStrategy.GRACEFUL):
        """
        Initialize the base profiler.
        
        Args:
            timeout_seconds: Default timeout for individual tests
            advancement_threshold: Threshold for advancing to expert profiler
            error_strategy: How to handle errors during profiling
        """
        self.timeout_seconds = timeout_seconds
        self.advancement_threshold = advancement_threshold
        self.error_strategy = error_strategy
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        
        # Performance tracking
        self._execution_stats = {
            'total_executions': 0,
            'total_time_ms': 0.0,
            'success_count': 0,
            'error_count': 0
        }
    
    # Required abstract properties
    @property
    @abstractmethod
    def profiler_name(self) -> str:
        """Unique identifier for this profiler."""
        pass
    
    @property
    @abstractmethod
    def profiler_tier(self) -> ProfilerTier:
        """Tier level (basic or expert)."""
        pass
        
    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description of what this profiler tests."""
        pass
    
    @property
    @abstractmethod
    def capability_tested(self) -> str:
        """What capability this profiler tests (e.g., 'sentiment_analysis')."""
        pass
    
    # Optional properties with defaults
    @property
    def version(self) -> str:
        """Profiler version for compatibility tracking."""
        return "1.0.0"
    
    @property
    def supported_modes(self) -> List[ProfilingMode]:
        """List of supported profiling modes."""
        return [ProfilingMode.QUICK, ProfilingMode.FULL, ProfilingMode.COMPREHENSIVE]
    
    @property
    def required_capabilities(self) -> List[str]:
        """List of model capabilities required for this profiler."""
        return ["text_generation"]
    
    @property
    def execution_stats(self) -> Dict[str, Any]:
        """Get profiler execution statistics."""
        stats = self._execution_stats.copy()
        if stats['total_executions'] > 0:
            stats['average_time_ms'] = stats['total_time_ms'] / stats['total_executions']
            stats['success_rate'] = stats['success_count'] / stats['total_executions']
        else:
            stats['average_time_ms'] = 0.0
            stats['success_rate'] = 0.0
        return stats
    
    # Required abstract methods
    @abstractmethod
    def get_test_cases(self, mode: ProfilingMode) -> List[ProfilerTestCase]:
        """
        Get test cases appropriate for the given profiling mode.
        
        Args:
            mode: Profiling mode determining test thoroughness
            
        Returns:
            List of ProfilerTestCase objects
            
        Example:
            >>> profiler = SomeProfiler()
            >>> test_cases = profiler.get_test_cases(ProfilingMode.FULL)
            >>> assert len(test_cases) >= 4  # Full mode should have 4+ tests
        """
        pass
        
    @abstractmethod
    def profile_model(self, framework) -> ProfilerResult:
        """
        Profile a model using the framework and return standardized results.
        
        Args:
            framework: GGUFFramework instance with loaded model
            
        Returns:
            ProfilerResult with standardized format
        """
        pass
    
    # Helper methods for profiler implementations
    def create_profiler_result(self, 
                              score: float,
                              test_results: List[Dict[str, Any]],
                              execution_time: float,
                              metadata: Optional[Dict[str, Any]] = None,
                              success: bool = True,
                              error_message: Optional[str] = None) -> ProfilerResult:
        """
        Create a standardized ProfilerResult.
        
        Args:
            score: Overall profiler score (0.0-1.0)
            test_results: List of individual test results
            execution_time: Time taken for profiling
            metadata: Additional metadata
            success: Whether profiling was successful
            error_message: Error message if failed
            
        Returns:
            Standardized ProfilerResult
        """
        # Update execution statistics
        self._execution_stats['total_executions'] += 1
        self._execution_stats['total_time_ms'] += execution_time * 1000
        if success:
            self._execution_stats['success_count'] += 1
        else:
            self._execution_stats['error_count'] += 1
        
        # Create result metadata
        result_metadata = {
            'profiler_version': self.version,
            'profiler_description': self.description,
            'capability_tested': self.capability_tested,
            'advancement_threshold': self.advancement_threshold,
            'test_count': len(test_results) if test_results else 0,
            'execution_stats': self.execution_stats,
            **(metadata or {})
        }
        
        return ProfilerResult(
            profiler_name=self.profiler_name,
            score=max(0.0, min(1.0, score)),  # Ensure score is in valid range
            tier=self.profiler_tier,
            execution_time=execution_time,
            success=success,
            test_results=test_results,
            error_message=error_message,
            metadata=result_metadata,
            timestamp=datetime.now()
        )

    def validate_framework_interface(self, framework) -> bool:
        """
        Validate that the framework has the required interface.
        
        Args:
            framework: Framework instance to validate
            
        Returns:
            True if framework interface is valid
            
        Raises:
            ValueError: If framework interface is invalid
        """
        required_methods = ['chat']
        required_properties = ['current_model']
        
        for method in required_methods:
            if not hasattr(framework, method) or not callable(getattr(framework, method)):
                raise ValueError(f"Framework missing required method: {method}")
        
        for prop in required_properties:
            if not hasattr(framework, prop):
                raise ValueError(f"Framework missing required property: {prop}")
        
        return True

    def execute_test_case(self, framework, test_case: ProfilerTestCase) -> ProfilerTestResult:
        """
        Execute a single test case against the model.
        
        Args:
            framework: Framework instance with loaded model
            test_case: Test case to execute
            
        Returns:
            ProfilerTestResult with execution details
        """
        start_time = time.time()
        
        try:
            # Validate framework interface
            self.validate_framework_interface(framework)
            
            # Execute the test
            response = framework.chat(test_case.prompt)
            execution_time = time.time() - start_time
            
            # Score the response
            score, passed = self.score_response(
                response.content if hasattr(response, 'content') else str(response),
                test_case.expected_output,
                test_case
            )
            
            return ProfilerTestResult(
                test_name=test_case.name,
                prompt=test_case.prompt,
                response=response.content if hasattr(response, 'content') else str(response),
                expected_output=test_case.expected_output,
                quality_score=score,
                passed=passed,
                execution_time=execution_time,
                metadata={
                    'test_metadata': test_case.metadata,
                    'response_metadata': response.metadata if hasattr(response, 'metadata') else {}
                }
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            self.logger.error(f"Test case '{test_case.name}' failed: {str(e)}")
            
            return ProfilerTestResult(
                test_name=test_case.name,
                prompt=test_case.prompt,
                response="",
                expected_output=test_case.expected_output,
                quality_score=0.0,
                passed=False,
                execution_time=execution_time,
                error_message=str(e)
            )

    def score_response(self, response: str, expected_output: Any, test_case: ProfilerTestCase) -> Tuple[float, bool]:
        """
        Score a response against expected output.
        
        This is a default implementation that subclasses can override.
        
        Args:
            response: Model response to score
            expected_output: Expected output for comparison
            test_case: Test case context
            
        Returns:
            Tuple of (score, passed) where score is 0.0-1.0
        """
        # Basic implementation - subclasses should override for specific scoring logic
        if isinstance(expected_output, str):
            # Simple string matching
            if expected_output.lower() in response.lower():
                return 1.0, True
            else:
                return 0.0, False
        elif isinstance(expected_output, (list, tuple)):
            # Check if any expected outputs are present
            for expected in expected_output:
                if str(expected).lower() in response.lower():
                    return 1.0, True
            return 0.0, False
        else:
            # Default: non-empty response gets 0.5
            return 0.5, len(response.strip()) > 0

    def calculate_overall_score(self, test_results: List[ProfilerTestResult]) -> float:
        """
        Calculate overall profiler score from test results.
        
        Args:
            test_results: List of test results
            
        Returns:
            Overall score between 0.0 and 1.0
        """
        if not test_results:
            return 0.0
        
        total_score = sum(result.score for result in test_results)
        return total_score / len(test_results)

    def should_advance_to_expert(self, score: float) -> bool:
        """
        Determine if this profiler's score qualifies for expert profiler.
        
        Args:
            score: Profiler score (0.0-1.0)
            
        Returns:
            True if should advance to expert tier
        """
        return (self.profiler_tier == ProfilerTier.BASIC and 
                score >= self.advancement_threshold)

    def get_profiler_info(self) -> Dict[str, Any]:
        """
        Get comprehensive profiler information.
        
        Returns:
            Dictionary with profiler metadata
        """
        return {
            'name': self.profiler_name,
            'tier': self.profiler_tier.value,
            'description': self.description,
            'capability_tested': self.capability_tested,
            'version': self.version,
            'supported_modes': [mode.value for mode in self.supported_modes],
            'required_capabilities': self.required_capabilities,
            'advancement_threshold': self.advancement_threshold,
            'execution_stats': self.execution_stats
        }


# Helper functions for test case creation
def create_simple_test_cases(test_data: List[Tuple[str, str, Any]], 
                           timeout: float = 30.0) -> List[ProfilerTestCase]:
    """
    Create simple test cases from basic test data.
    
    Args:
        test_data: List of (name, prompt, expected_output) tuples
        timeout: Default timeout for tests
        
    Returns:
        List of ProfilerTestCase objects
    """
    return [
        ProfilerTestCase(
            name=name,
            prompt=prompt,
            expected_output=expected,
            timeout_seconds=timeout
        )
        for name, prompt, expected in test_data
    ]


def validate_profiler_implementation(profiler_class) -> Tuple[bool, List[str]]:
    """
    Validate that a profiler class implements the required interface.
    
    Args:
        profiler_class: Profiler class to validate
        
    Returns:
        Tuple of (is_valid, list_of_issues)
    """
    issues = []
    
    try:
        # Check inheritance
        if not issubclass(profiler_class, BaseProfiler):
            issues.append(f"{profiler_class.__name__} does not inherit from BaseProfiler")
            return False, issues
        
        # Check required abstract methods
        required_methods = ['profiler_name', 'profiler_tier', 'description', 
                          'capability_tested', 'get_test_cases', 'profile_model']
        for method in required_methods:
            if not hasattr(profiler_class, method):
                issues.append(f"Missing required method: {method}")
        
        # Try to instantiate
        try:
            instance = profiler_class()
        except Exception as e:
            issues.append(f"Cannot instantiate profiler: {str(e)}")
            return False, issues
        
        # Check properties return expected types
        try:
            if not isinstance(instance.profiler_name, str):
                issues.append("profiler_name must return string")
            
            if not isinstance(instance.profiler_tier, ProfilerTier):
                issues.append("profiler_tier must return ProfilerTier enum")
            
            if not isinstance(instance.description, str):
                issues.append("description must return string")
                
            if not isinstance(instance.capability_tested, str):
                issues.append("capability_tested must return string")
            
            # Test get_test_cases method
            test_cases = instance.get_test_cases(ProfilingMode.QUICK)
            if not isinstance(test_cases, list):
                issues.append("get_test_cases must return list")
            elif test_cases and not isinstance(test_cases[0], ProfilerTestCase):
                issues.append("get_test_cases must return list of ProfilerTestCase objects")
                
        except Exception as e:
            issues.append(f"Error validating profiler properties: {str(e)}")
        
        return len(issues) == 0, issues
        
    except Exception as e:
        issues.append(f"Validation error: {str(e)}")
        return False, issues


# Export main classes and functions
__all__ = [
    'BaseProfiler',
    'ProfilingMode',
    'ProfilerTier', 
    'ProfilerTestCase',
    'ProfilerTestResult',
    'create_simple_test_cases',
    'validate_profiler_implementation'
]