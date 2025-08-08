"""
profilers/basic/sentiment_basic_profiler.py - Basic Sentiment Analysis Profiler for GGUF Framework (FIXED)

Part of the GGUF Framework project.
Implements basic sentiment analysis profiling for stage 1 model screening following the tiered profiling architecture.

Key Features:
- Quick sentiment analysis capability testing (15-30 seconds total)
- 4 complexity levels for progressive capability assessment
- Clear positive/negative/neutral sentiment detection
- Mixed sentiment handling and contextual analysis
- Integration with tiered profiling system

FIXES APPLIED:
- Fixed ProfilerTestResult constructor to use correct parameter names
- Fixed BaseTaskMetrics parameter usage to match types.py definition
- Corrected response_time_ms vs execution_time inconsistencies
- Fixed analysis_data vs metadata parameter naming

Tier: Basic (Stage 1 Screening)
Purpose: Identify models capable of basic sentiment analysis tasks
Target Time: 15-30 seconds execution
Advancement Threshold: 0.7+ score to qualify for expert profiler

Integration:
- Extends base_profiler.py abstract class
- Uses existing types.py ProfilerResult structure
- Follows existing error handling patterns from exceptions.py
- Integrates with profiler discovery system

Author: GGUF Framework Project
Version: 1.0.1 (FIXED)
"""

import sys
sys.path.insert(0, "O:/SPPE/Analytics/Scripts")
import setup_paths

import time
import json
import logging
import re
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass
from enum import Enum

# Project imports
from llm.gguf.gguf_types import GGUFResponse, ModelInfo, ProfilerResult, BaseTaskMetrics
from llm.gguf.exceptions import GGUFError, handle_error, ErrorStrategy
from llm.gguf.utils import validate_json_file, ensure_directory_exists, format_execution_time

# Import base profiler components
try:
    from llm.gguf.model_profiling.base_profiler import (
        BaseProfiler, ProfilingMode, ProfilerTier, ProfilerTestCase, 
        ProfilerTestResult
    )
except ImportError:
    # Fallback for development/testing
    from base_profiler import (
        BaseProfiler, ProfilingMode, ProfilerTier, ProfilerTestCase,
        ProfilerTestResult
    )

logger = logging.getLogger(__name__)


def normalize_profiling_mode(mode: Union[str, 'ProfilingMode']) -> 'ProfilingMode':
    """Handle both string and enum profiling modes."""
    if isinstance(mode, str):
        mode_map = {
            'quick': ProfilingMode.QUICK,
            'full': ProfilingMode.FULL,
            'comprehensive': ProfilingMode.COMPREHENSIVE
        }
        return mode_map.get(mode.lower(), ProfilingMode.FULL)
    return mode


@dataclass
class SentimentTestCase:
    """Test case for sentiment analysis profiling."""
    level: int
    prompt: str
    expected_sentiment: str
    text_to_analyze: str
    description: str
    timeout_seconds: int = 20
    min_quality_threshold: float = 0.6
    acceptable_sentiments: List[str] = None
    
    def __post_init__(self):
        if self.acceptable_sentiments is None:
            self.acceptable_sentiments = [self.expected_sentiment]


class SentimentBasicProfiler(BaseProfiler):
    """
    Basic sentiment analysis profiler for fundamental capability screening.
    Tests basic sentiment analysis abilities across 4 complexity levels.
    """
    
    @property
    def profiler_name(self) -> str:
        return "sentiment_basic"
    
    @property
    def profiler_tier(self) -> ProfilerTier:
        return ProfilerTier.BASIC
    
    @property
    def capability_tested(self) -> str:
        return "sentiment_analysis"
    
    @property
    def profiler_category(self) -> str:
        """Category of profiler for organizational purposes."""
        return "analysis_basic"
    
    @property
    def description(self) -> str:
        return "Basic sentiment analysis profiler - Fundamental capability screening (Levels 1-4)"
    
    
    def __init__(self, error_strategy: Optional[ErrorStrategy] = None):
        """Initialize the basic sentiment analysis profiler."""
        super().__init__(
            timeout_seconds=30.0,          # Default timeout
            advancement_threshold=0.7,     # Threshold for expert profiler advancement  
            error_strategy=error_strategy or ErrorStrategy.GRACEFUL
        )
        self.test_cases = self._create_test_cases()
    
    def _create_test_cases(self) -> Dict[int, List[SentimentTestCase]]:
        """Create test cases for fundamental sentiment analysis capabilities."""
        
        return {
            # Level 1: Simple Clear Sentiment
            1: [
                SentimentTestCase(
                    level=1,
                    prompt="Analyze the sentiment of this text: '{text}'\nProvide only the sentiment (positive, negative, or neutral).",
                    expected_sentiment="positive",
                    text_to_analyze="I love this product! It's amazing and works perfectly.",
                    description="Clear positive sentiment",
                    acceptable_sentiments=["positive"]
                ),
                SentimentTestCase(
                    level=1,
                    prompt="Analyze the sentiment of this text: '{text}'\nProvide only the sentiment (positive, negative, or neutral).",
                    expected_sentiment="negative",
                    text_to_analyze="This is terrible. I hate it and want my money back.",
                    description="Clear negative sentiment",
                    acceptable_sentiments=["negative"]
                ),
                SentimentTestCase(
                    level=1,
                    prompt="Analyze the sentiment of this text: '{text}'\nProvide only the sentiment (positive, negative, or neutral).",
                    expected_sentiment="neutral",
                    text_to_analyze="The meeting is scheduled for 3 PM today in conference room B.",
                    description="Clear neutral statement",
                    acceptable_sentiments=["neutral"]
                )
            ],
            
            # Level 2: Moderate Sentiment with Context
            2: [
                SentimentTestCase(
                    level=2,
                    prompt="Analyze the sentiment of this text: '{text}'\nProvide only the sentiment (positive, negative, or neutral).",
                    expected_sentiment="positive",
                    text_to_analyze="Despite some minor issues, the overall experience was quite good and I'd recommend it.",
                    description="Positive with caveats",
                    acceptable_sentiments=["positive"]
                ),
                SentimentTestCase(
                    level=2,
                    prompt="Analyze the sentiment of this text: '{text}'\nProvide only the sentiment (positive, negative, or neutral).",
                    expected_sentiment="negative",
                    text_to_analyze="While it has some good features, the poor customer service and high price make it not worth it.",
                    description="Negative with positives mentioned",
                    acceptable_sentiments=["negative"]
                )
            ],
            
            # Level 3: Subtle or Complex Sentiment
            3: [
                SentimentTestCase(
                    level=3,
                    prompt="Analyze the sentiment of this text: '{text}'\nProvide only the sentiment (positive, negative, or neutral).",
                    expected_sentiment="positive",
                    text_to_analyze="I wasn't expecting much, but this actually exceeded my expectations in several ways.",
                    description="Subtle positive surprise",
                    acceptable_sentiments=["positive"]
                ),
                SentimentTestCase(
                    level=3,
                    prompt="Analyze the sentiment of this text: '{text}'\nProvide only the sentiment (positive, negative, or neutral).",
                    expected_sentiment="negative",
                    text_to_analyze="It's adequate, I suppose, though I can't help feeling disappointed with what I got for the price.",
                    description="Understated negative",
                    acceptable_sentiments=["negative"]
                )
            ],
            
            # Level 4: Mixed/Ambiguous Sentiment
            4: [
                SentimentTestCase(
                    level=4,
                    prompt="Analyze the sentiment of this text: '{text}'\nProvide only the sentiment (positive, negative, or neutral).",
                    expected_sentiment="neutral",
                    text_to_analyze="The quarterly results show steady growth in some sectors while others experienced decline. Market analysts have mixed opinions on the sustainability of current trends.",
                    description="Balanced neutral with mixed indicators",
                    acceptable_sentiments=["neutral"]
                )
            ]
        }
    
    def get_test_cases(self, mode: ProfilingMode = ProfilingMode.FULL) -> List[ProfilerTestCase]:
        """Get test cases based on profiling mode."""
        test_levels = self._get_test_levels_for_mode(mode)
        
        test_cases = []
        for level in test_levels:
            if level in self.test_cases:
                for sentiment_test in self.test_cases[level]:
                    test_case = ProfilerTestCase(
                        name=f"sentiment_level_{level}_{sentiment_test.description.replace(' ', '_')}",
                        prompt=sentiment_test.prompt.format(text=sentiment_test.text_to_analyze),
                        expected_output=sentiment_test.expected_sentiment,
                        timeout_seconds=sentiment_test.timeout_seconds,
                        metadata={
                            'level': level,
                            'expected_sentiment': sentiment_test.expected_sentiment,
                            'acceptable_sentiments': sentiment_test.acceptable_sentiments,
                            'text_to_analyze': sentiment_test.text_to_analyze,
                            'description': sentiment_test.description,
                            'min_quality_threshold': sentiment_test.min_quality_threshold
                        }
                    )
                    test_cases.append(test_case)
        
        return test_cases
    
    def profile_model(self, framework) -> ProfilerResult:
        """Profile a model's basic sentiment analysis capabilities."""
        start_time = time.time()
        
        try:
            logger.info(f"Starting basic sentiment analysis profiling")
            
            # Get test cases for full mode
            test_cases = self.get_test_cases(ProfilingMode.FULL)
            test_results = []
            
            # Execute all test cases
            for test_case in test_cases:
                result = self._execute_test_case(framework, test_case)
                test_results.append(result)
                
                logger.debug(f"Test '{test_case.name}': {'✓' if result.success else '✗'} "
                        f"(Score: {result.quality_score:.2f})")
            
            # Calculate metrics
            total_score = self._calculate_overall_score(test_results)
            execution_time = time.time() - start_time
            success_count = len([r for r in test_results if r.success])
            total_count = len(test_results)
            
            # ✅ FIXED: Create BaseTaskMetrics object with correct parameters
            base_metrics = BaseTaskMetrics(
                success_rate=success_count / total_count if total_count > 0 else 0.0,
                response_time_ms=sum(r.response_time_ms for r in test_results) / total_count if total_count > 0 else 0.0,
                error_rate=1.0 - (success_count / total_count) if total_count > 0 else 1.0,
                quality_score=total_score,
                consistency_score=0.8,  # Could calculate this from result variance
                total_tests=total_count,
                execution_time_seconds=execution_time,
                supports_capability=success_count >= total_count * 0.5,
                supports_sentiment_analysis=True  # ✅ This parameter exists in BaseTaskMetrics
            )
            
            # Determine success
            success = success_count >= total_count * 0.25
            
            # ✅ FIXED: Create ProfilerResult correctly
            result = ProfilerResult(
                profiler_name=self.profiler_name,
                metrics=base_metrics,
                tier=self.profiler_tier,
                success=success,
                test_results=[{
                    'test_name': r.test_name,
                    'success': r.success,
                    'quality_score': r.quality_score,  # ✅ Fixed: was 'score'
                    'response_time_ms': r.response_time_ms,  # ✅ Fixed: was 'execution_time'
                    'expected': r.expected_output,
                    'actual': r.actual_output,
                    'error': r.error_message,
                    'analysis_data': r.analysis_data  # ✅ Fixed: was 'metadata'
                } for r in test_results],
                metadata={
                    'profiler_version': '1.0.0',
                    'capability_tested': self.capability_tested,
                    'test_count': len(test_results),
                    'successful_tests': success_count,
                    'advancement_eligible': total_score >= 0.7
                }
            )
            
            success_rate = success_count / total_count if total_count > 0 else 0
            logger.info(f"Basic sentiment analysis profiling completed: {success_rate:.1%} success rate, "
                    f"score: {total_score:.3f}")
            
            return result
            
        except Exception as e:
            logger.error(f"Basic sentiment analysis profiling failed: {e}")
            
            # ✅ FIXED: Create BaseTaskMetrics for error case
            error_metrics = BaseTaskMetrics(
                success_rate=0.0,
                error_rate=1.0,
                execution_time_seconds=time.time() - start_time,
                supports_sentiment_analysis=False
            )
            
            return ProfilerResult(
                profiler_name=self.profiler_name,
                metrics=error_metrics,
                tier=self.profiler_tier,
                success=False,
                error_message=str(e),
                metadata={
                    'profiler_version': '1.0.0',
                    'capability_tested': self.capability_tested,
                    'error_type': type(e).__name__
                }
            )
    
    def _get_test_levels_for_mode(self, mode: ProfilingMode) -> List[int]:
        """Determine which complexity levels to test based on mode."""
        if mode == ProfilingMode.QUICK:
            return [1, 2]  # Just basic capabilities
        elif mode == ProfilingMode.FULL:
            return [1, 2, 3, 4]  # All basic levels
        elif mode == ProfilingMode.COMPREHENSIVE:
            return [1, 2, 3, 4]  # Same as full for basic profiler
        else:
            return [1, 2, 3]  # Default
    
    def _execute_test_case(self, framework, test_case: ProfilerTestCase) -> ProfilerTestResult:
        """Execute a single sentiment analysis test case."""
        start_time = time.time()
        
        try:
            # Send prompt to model
            response = framework.chat(test_case.prompt)
            execution_time = time.time() - start_time
            
            if not response.success:
                # ✅ FIXED: Use correct ProfilerTestResult constructor parameters
                return ProfilerTestResult(
                    test_name=test_case.name,
                    success=False,
                    response_time_ms=execution_time * 1000,  # ✅ Fixed: convert to ms
                    quality_score=0.0,  # ✅ Fixed: was 'score'
                    expected_output=test_case.expected_output,
                    actual_output="",  # ✅ Fixed: was None, but field expects str
                    error_message=f"Framework error: {getattr(response, 'error_message', 'Unknown error')}",
                    analysis_data=test_case.metadata  # ✅ Fixed: was 'metadata'
                )
            
            # Analyze sentiment from response
            detected_sentiment, confidence = self._analyze_sentiment_response(
                response.content, 
                test_case.metadata.get('acceptable_sentiments', [test_case.expected_output])
            )
            
            # Calculate score based on correctness and confidence
            score = self._calculate_test_score(
                expected=test_case.expected_output,
                detected=detected_sentiment,
                confidence=confidence,
                acceptable=test_case.metadata.get('acceptable_sentiments', [test_case.expected_output])
            )
            
            success = score >= test_case.metadata.get('min_quality_threshold', 0.6)
            
            # ✅ FIXED: Use correct ProfilerTestResult constructor parameters
            return ProfilerTestResult(
                test_name=test_case.name,
                success=success,
                response_time_ms=execution_time * 1000,  # ✅ Fixed: convert to ms and use correct name
                quality_score=score,  # ✅ Fixed: was 'score'
                expected_output=test_case.expected_output,
                actual_output=detected_sentiment,
                error_message=None,
                analysis_data={  # ✅ Fixed: was 'metadata'
                    **test_case.metadata,
                    'detected_sentiment': detected_sentiment,
                    'confidence': confidence,
                    'response_content': response.content[:200] + "..." if len(response.content) > 200 else response.content
                }
            )
            
        except Exception as e:
            # ✅ FIXED: Use correct ProfilerTestResult constructor parameters
            return ProfilerTestResult(
                test_name=test_case.name,
                success=False,
                response_time_ms=(time.time() - start_time) * 1000,  # ✅ Fixed: convert to ms
                quality_score=0.0,  # ✅ Fixed: was 'score'
                expected_output=test_case.expected_output,
                actual_output="",  # ✅ Fixed: was None, but field expects str
                error_message=str(e),
                analysis_data=test_case.metadata  # ✅ Fixed: was 'metadata'
            )
    
    def _analyze_sentiment_response(self, response_content: str, acceptable_sentiments: List[str]) -> tuple[str, float]:
        """Analyze the model's response to extract sentiment and confidence."""
        if not response_content:
            return 'unknown', 0.0
        
        content_lower = response_content.lower()
        
        # Simple pattern matching for sentiment detection
        sentiment_patterns = {
            'positive': ['positive', 'good', 'great', 'excellent', 'love', 'like', 'happy', 'pleased'],
            'negative': ['negative', 'bad', 'terrible', 'awful', 'hate', 'dislike', 'angry', 'disappointed'],
            'neutral': ['neutral', 'okay', 'average', 'moderate', 'mixed', 'neither']
        }
        
        detected_sentiment = 'unknown'
        max_score = 0
        
        for sentiment, keywords in sentiment_patterns.items():
            score = sum(1 for keyword in keywords if keyword in content_lower)
            if score > max_score:
                max_score = score
                detected_sentiment = sentiment
        
        # Calculate confidence based on keyword matches and response clarity
        confidence = min(1.0, max_score / 3.0)  # Normalize to 0-1 scale
        
        # Boost confidence if detected sentiment is in acceptable list
        if detected_sentiment in acceptable_sentiments:
            confidence = min(1.0, confidence + 0.2)
        
        return detected_sentiment, confidence
    
    def _calculate_test_score(self, expected: str, detected: str, confidence: float, acceptable: List[str]) -> float:
        """Calculate score for a single test case."""
        if detected in acceptable:
            # Correct sentiment detected
            base_score = 1.0
        elif detected == 'unknown':
            # No sentiment detected
            base_score = 0.0
        else:
            # Wrong sentiment detected
            base_score = 0.2  # Partial credit for attempting analysis
        
        # Apply confidence weighting
        final_score = base_score * (0.7 + 0.3 * confidence)  # 70% accuracy, 30% confidence
        
        return min(1.0, final_score)
    
    def _calculate_overall_score(self, test_results: List[ProfilerTestResult]) -> float:
        """Calculate overall profiler score from individual test results."""
        if not test_results:
            return 0.0
        
        # Weight by complexity level
        level_weights = {1: 1.0, 2: 1.2, 3: 1.5, 4: 2.0}
        
        total_weighted_score = 0.0
        total_weight = 0.0
        
        for result in test_results:
            level = result.analysis_data.get('level', 1)  # ✅ Fixed: was result.metadata
            weight = level_weights.get(level, 1.0)
            
            total_weighted_score += result.quality_score * weight  # ✅ Fixed: was result.score
            total_weight += weight
        
        return total_weighted_score / total_weight if total_weight > 0 else 0.0


# Export the basic profiler
__all__ = ['SentimentBasicProfiler', 'SentimentTestCase', 'normalize_profiling_mode']


def validate_sentiment_basic_profiler() -> bool:
    """Validate the basic sentiment analysis profiler implementation."""
    try:
        profiler = SentimentBasicProfiler()
        
        # Basic validation checks
        assert profiler.profiler_name == "sentiment_basic"
        assert profiler.profiler_tier == ProfilerTier.BASIC
        assert profiler.capability_tested == "sentiment_analysis"
        assert len(profiler.test_cases) == 4  # 4 complexity levels
        
        # Check test cases structure
        for level in range(1, 5):
            assert level in profiler.test_cases
            assert len(profiler.test_cases[level]) > 0
            for test_case in profiler.test_cases[level]:
                assert isinstance(test_case, SentimentTestCase)
                assert test_case.level == level
                assert test_case.prompt
                assert test_case.text_to_analyze
                assert test_case.expected_sentiment
        
        # Test get_test_cases method
        test_cases = profiler.get_test_cases(ProfilingMode.FULL)
        assert len(test_cases) > 0
        assert all(isinstance(tc, ProfilerTestCase) for tc in test_cases)
        
        print("✅ Basic Sentiment Analysis Profiler validation passed")
        return True
        
    except Exception as e:
        print(f"❌ Basic Sentiment Analysis Profiler validation failed: {e}")
        return False


if __name__ == "__main__":
    # Run validation
    validate_sentiment_basic_profiler()