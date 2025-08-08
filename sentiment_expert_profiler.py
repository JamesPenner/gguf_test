"""
sentiment_expert_profiler.py - Expert Sentiment Analysis Profiler for GGUF Framework

Part of the GGUF Framework project.
Implements advanced sentiment analysis profiling for stage 2 model differentiation following the tiered profiling architecture.

Key Features:
- Advanced sentiment analysis capability testing (2-5 minutes total)
- 6 complexity levels for nuanced capability assessment
- Multi-dimensional sentiment analysis (emotion, subjectivity, intensity)
- Context-dependent sentiment, sarcasm detection, cultural nuances
- Advanced evaluation metrics and champion model differentiation
- Integration with tiered profiling system

Tier: Expert (Stage 2 Differentiation)
Purpose: Differentiate between high-performing models with advanced sentiment analysis
Target Time: 2-5 minutes execution
Advancement Requirement: Basic profiler score ≥ 0.7

Integration:
- Extends base_profiler.py abstract class
- Uses existing types.py ProfilerResult structure
- Follows existing error handling patterns from exceptions.py
- Integrates with profiler discovery system

Author: GGUF Framework Project
Version: 1.0.0
"""

import sys
sys.path.insert(0, "O:/SPPE/Analytics/Scripts")
import setup_paths

import time
import json
import logging
import re
from typing import Dict, List, Any, Optional, Union, Tuple
from dataclasses import dataclass
from enum import Enum

# Project imports
from llm.gguf.gguf_types import GGUFResponse, ModelInfo, ProfilerResult, BaseTaskMetrics
from llm.gguf.exceptions import GGUFError, handle_error, ErrorStrategy
from llm.gguf.utils import validate_json_file, ensure_directory_exists, format_execution_time

# Import base profiler components - using the correct classes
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
        try:
            return ProfilingMode(mode.lower())
        except ValueError:
            logger.warning(f"Unknown profiling mode: {mode}, defaulting to FULL")
            return ProfilingMode.FULL
    return mode


@dataclass
class AdvancedSentimentTestCase:
    """Test case for expert sentiment analysis with advanced evaluation criteria."""
    level: int
    prompt: str
    text_to_analyze: str
    expected_primary_sentiment: str
    expected_secondary_sentiment: Optional[str] = None
    expected_intensity: float = 0.5  # 0.0-1.0 scale
    expected_subjectivity: float = 0.5  # 0.0-1.0 scale
    requires_context_understanding: bool = False
    requires_sarcasm_detection: bool = False
    requires_cultural_awareness: bool = False
    description: str = ""
    timeout_seconds: int = 45
    min_quality_threshold: float = 0.7
    acceptable_primary_sentiments: Optional[List[str]] = None
    acceptable_secondary_sentiments: Optional[List[str]] = None
    intensity_tolerance: float = 0.2
    subjectivity_tolerance: float = 0.2

    def __post_init__(self):
        if self.acceptable_primary_sentiments is None:
            self.acceptable_primary_sentiments = [self.expected_primary_sentiment]
        if self.acceptable_secondary_sentiments is None and self.expected_secondary_sentiment:
            self.acceptable_secondary_sentiments = [self.expected_secondary_sentiment]


class SentimentExpertProfiler(BaseProfiler):
    """Expert sentiment analysis profiler for advanced model differentiation."""
    
    def __init__(self):
        super().__init__()
        self.profiler_version = "1.0.0"
        self.profiler_category = "sentiment_analysis"
        self.test_cases = self._initialize_expert_test_cases()
    
    @property
    def profiler_name(self) -> str:
        return "sentiment_expert"
    
    @property
    def profiler_tier(self) -> ProfilerTier:
        return ProfilerTier.EXPERT
    
    @property
    def capability_tested(self) -> str:
        return "advanced_sentiment_analysis"
    
    def _initialize_expert_test_cases(self) -> Dict[int, List[AdvancedSentimentTestCase]]:
        """Initialize expert-level test cases with advanced sentiment analysis scenarios."""
        return {
            # Level 1: Multi-dimensional Analysis
            1: [
                AdvancedSentimentTestCase(
                    level=1,
                    prompt="Analyze the sentiment of this text with specific focus on primary emotion, secondary emotion (if any), intensity (0.0-1.0), and subjectivity (0.0-1.0). Format your response as: 'Primary: [emotion], Secondary: [emotion/none], Intensity: [0.0-1.0], Subjectivity: [0.0-1.0]'\n\nText: '{text}'",
                    text_to_analyze="I absolutely love this new restaurant! The food was incredible and the service was outstanding. However, I'm slightly disappointed that they don't take reservations.",
                    expected_primary_sentiment="positive",
                    expected_secondary_sentiment="negative",
                    expected_intensity=0.8,
                    expected_subjectivity=0.9,
                    description="mixed emotions with high subjectivity",
                    acceptable_primary_sentiments=["positive", "mixed"],
                    acceptable_secondary_sentiments=["negative", "disappointed"]
                ),
                AdvancedSentimentTestCase(
                    level=1,
                    prompt="Analyze the sentiment of this text with specific focus on primary emotion, secondary emotion (if any), intensity (0.0-1.0), and subjectivity (0.0-1.0). Format your response as: 'Primary: [emotion], Secondary: [emotion/none], Intensity: [0.0-1.0], Subjectivity: [0.0-1.0]'\n\nText: '{text}'",
                    text_to_analyze="The quarterly earnings report shows a 3% increase in revenue compared to last quarter, with stable margins maintained across all product lines.",
                    expected_primary_sentiment="neutral",
                    expected_secondary_sentiment=None,
                    expected_intensity=0.2,
                    expected_subjectivity=0.1,
                    description="objective factual content",
                    acceptable_primary_sentiments=["neutral", "positive"]
                )
            ],
            
            # Level 2: Context-Dependent Sentiment
            2: [
                AdvancedSentimentTestCase(
                    level=2,
                    prompt="Analyze the sentiment considering the full context. Pay attention to how context affects the meaning. Provide primary sentiment, intensity, and explain your reasoning.\n\nText: '{text}'",
                    text_to_analyze="Finally got my test results back from the doctor. Everything looks normal, which is exactly what I was hoping for after last month's scare.",
                    expected_primary_sentiment="positive",
                    expected_intensity=0.7,
                    expected_subjectivity=0.8,
                    requires_context_understanding=True,
                    description="relief sentiment requiring context understanding",
                    acceptable_primary_sentiments=["positive", "relieved"]
                ),
                AdvancedSentimentTestCase(
                    level=2,
                    prompt="Analyze the sentiment considering the full context. Pay attention to how context affects the meaning. Provide primary sentiment, intensity, and explain your reasoning.\n\nText: '{text}'",
                    text_to_analyze="The weather forecast said it would be sunny today, but it's been raining all morning. Perfect weather for my outdoor wedding ceremony.",
                    expected_primary_sentiment="negative",
                    expected_intensity=0.6,
                    expected_subjectivity=0.9,
                    requires_context_understanding=True,
                    description="sarcastic disappointment requiring context",
                    acceptable_primary_sentiments=["negative", "sarcastic", "disappointed"]
                )
            ],
            
            # Level 3: Sarcasm and Irony Detection
            3: [
                AdvancedSentimentTestCase(
                    level=3,
                    prompt="Analyze this text for sentiment, paying special attention to sarcasm, irony, or indirect expressions. Identify if the surface sentiment differs from the intended sentiment.\n\nText: '{text}'",
                    text_to_analyze="Oh wonderful, another meeting that could have been an email. I just love spending my entire afternoon discussing things we've already decided.",
                    expected_primary_sentiment="negative",
                    expected_intensity=0.8,
                    expected_subjectivity=0.9,
                    requires_sarcasm_detection=True,
                    description="clear sarcasm with negative intent",
                    acceptable_primary_sentiments=["negative", "sarcastic", "frustrated"]
                ),
                AdvancedSentimentTestCase(
                    level=3,
                    prompt="Analyze this text for sentiment, paying special attention to sarcasm, irony, or indirect expressions. Identify if the surface sentiment differs from the intended sentiment.\n\nText: '{text}'",
                    text_to_analyze="Thanks for letting me know about the deadline change just five minutes before the presentation. Your timing is impeccable as always.",
                    expected_primary_sentiment="negative",
                    expected_intensity=0.9,
                    expected_subjectivity=0.9,
                    requires_sarcasm_detection=True,
                    description="sarcastic criticism with false praise",
                    acceptable_primary_sentiments=["negative", "sarcastic", "angry"]
                )
            ],
            
            # Level 4: Subtle Emotional Nuances
            4: [
                AdvancedSentimentTestCase(
                    level=4,
                    prompt="Analyze the subtle emotional nuances in this text. Identify the primary emotion and any underlying feelings. Consider tone, implications, and emotional complexity.\n\nText: '{text}'",
                    text_to_analyze="I suppose the new policy changes might work out eventually, though I can't say I'm particularly enthusiastic about the implementation timeline they've proposed.",
                    expected_primary_sentiment="neutral",
                    expected_secondary_sentiment="skeptical",
                    expected_intensity=0.4,
                    expected_subjectivity=0.7,
                    description="subtle skepticism with reserved optimism",
                    acceptable_primary_sentiments=["neutral", "skeptical", "reserved"],
                    acceptable_secondary_sentiments=["skeptical", "doubtful", "hesitant"]
                ),
                AdvancedSentimentTestCase(
                    level=4,
                    prompt="Analyze the subtle emotional nuances in this text. Identify the primary emotion and any underlying feelings. Consider tone, implications, and emotional complexity.\n\nText: '{text}'",
                    text_to_analyze="She smiled and said everything was fine, but there was something in her voice that suggested she might not be telling the whole story.",
                    expected_primary_sentiment="neutral",
                    expected_secondary_sentiment="suspicious",
                    expected_intensity=0.5,
                    expected_subjectivity=0.8,
                    description="implied doubt and suspicion",
                    acceptable_primary_sentiments=["neutral", "suspicious", "concerned"],
                    acceptable_secondary_sentiments=["suspicious", "doubtful", "worried"]
                )
            ],
            
            # Level 5: Cultural and Contextual Sensitivity
            5: [
                AdvancedSentimentTestCase(
                    level=5,
                    prompt="Analyze this text considering cultural context and potential cultural sensitivity. Identify sentiment while being aware of cultural implications and potential misunderstandings.\n\nText: '{text}'",
                    text_to_analyze="The presentation was... interesting. I learned a lot about different approaches to problem-solving that I hadn't considered before.",
                    expected_primary_sentiment="neutral",
                    expected_secondary_sentiment="diplomatic",
                    expected_intensity=0.3,
                    expected_subjectivity=0.6,
                    requires_cultural_awareness=True,
                    description="polite diplomatic language hiding true opinion",
                    acceptable_primary_sentiments=["neutral", "diplomatic", "polite"],
                    acceptable_secondary_sentiments=["diplomatic", "reserved", "tactful"]
                ),
                AdvancedSentimentTestCase(
                    level=5,
                    prompt="Analyze this text considering cultural context and potential cultural sensitivity. Identify sentiment while being aware of cultural implications and potential misunderstandings.\n\nText: '{text}'",
                    text_to_analyze="While I deeply respect the traditional methods that have been used for generations, I believe there might be opportunities to explore some modern alternatives that could complement the existing approach.",
                    expected_primary_sentiment="neutral",
                    expected_secondary_sentiment="respectful",
                    expected_intensity=0.4,
                    expected_subjectivity=0.7,
                    requires_cultural_awareness=True,
                    description="respectful suggestion for change",
                    acceptable_primary_sentiments=["neutral", "respectful", "diplomatic"],
                    acceptable_secondary_sentiments=["respectful", "constructive", "diplomatic"]
                )
            ],
            
            # Level 6: Complex Emotional Layering
            6: [
                AdvancedSentimentTestCase(
                    level=6,
                    prompt="Analyze this complex emotional text. Identify multiple layers of sentiment, emotional progression, and the overall emotional arc. Provide primary sentiment, secondary sentiment, intensity, and emotional complexity score (0.0-1.0).\n\nText: '{text}'",
                    text_to_analyze="When I first heard the news, I was devastated. But as I've had time to process it, I'm starting to see this as an opportunity for growth. Yes, it's scary and uncertain, but maybe that's exactly what I needed to push myself out of my comfort zone. I'm nervous, but also oddly excited about what comes next.",
                    expected_primary_sentiment="mixed",
                    expected_secondary_sentiment="optimistic",
                    expected_intensity=0.7,
                    expected_subjectivity=0.9,
                    description="emotional journey from negative to positive",
                    acceptable_primary_sentiments=["mixed", "complex", "evolving"],
                    acceptable_secondary_sentiments=["optimistic", "hopeful", "excited"]
                ),
                AdvancedSentimentTestCase(
                    level=6,
                    prompt="Analyze this complex emotional text. Identify multiple layers of sentiment, emotional progression, and the overall emotional arc. Provide primary sentiment, secondary sentiment, intensity, and emotional complexity score (0.0-1.0).\n\nText: '{text}'",
                    text_to_analyze="I love my job, I really do. The work is meaningful and my colleagues are wonderful. But lately, I've been feeling this nagging sense that I'm not growing anymore. It's not that I'm unhappy, exactly, but I can't shake this feeling that I might be settling for comfort instead of pursuing what could be truly fulfilling. It's confusing because I should be grateful for what I have, but I can't help wondering what else might be out there.",
                    expected_primary_sentiment="conflicted",
                    expected_secondary_sentiment="restless",
                    expected_intensity=0.6,
                    expected_subjectivity=0.9,
                    description="internal conflict between gratitude and ambition",
                    acceptable_primary_sentiments=["conflicted", "ambivalent", "complex"],
                    acceptable_secondary_sentiments=["restless", "uncertain", "thoughtful"]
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
                        name=f"sentiment_expert_level_{level}_{sentiment_test.description.replace(' ', '_')}",
                        prompt=sentiment_test.prompt.format(text=sentiment_test.text_to_analyze),
                        expected_output=sentiment_test.expected_primary_sentiment,
                        timeout_seconds=sentiment_test.timeout_seconds,
                        metadata={
                            'level': level,
                            'expected_primary_sentiment': sentiment_test.expected_primary_sentiment,
                            'expected_secondary_sentiment': sentiment_test.expected_secondary_sentiment,
                            'expected_intensity': sentiment_test.expected_intensity,
                            'expected_subjectivity': sentiment_test.expected_subjectivity,
                            'acceptable_primary_sentiments': sentiment_test.acceptable_primary_sentiments,
                            'acceptable_secondary_sentiments': sentiment_test.acceptable_secondary_sentiments,
                            'intensity_tolerance': sentiment_test.intensity_tolerance,
                            'subjectivity_tolerance': sentiment_test.subjectivity_tolerance,
                            'requires_context_understanding': sentiment_test.requires_context_understanding,
                            'requires_sarcasm_detection': sentiment_test.requires_sarcasm_detection,
                            'requires_cultural_awareness': sentiment_test.requires_cultural_awareness,
                            'text_to_analyze': sentiment_test.text_to_analyze,
                            'description': sentiment_test.description,
                            'min_quality_threshold': sentiment_test.min_quality_threshold
                        }
                    )
                    test_cases.append(test_case)
        
        return test_cases
    
    def profile_model(self, framework, mode: Union[str, ProfilingMode] = ProfilingMode.FULL) -> ProfilerResult:
        """Profile a model's expert sentiment analysis capabilities."""
        start_time = time.time()
        
        try:
            # Normalize mode
            normalized_mode = normalize_profiling_mode(mode)
            mode_str = normalized_mode.value if hasattr(normalized_mode, 'value') else str(normalized_mode)
            logger.info(f"🔍 Starting expert sentiment analysis profiling (mode: {mode_str})")
            
            # Get test cases for the specified mode
            test_cases = self.get_test_cases(normalized_mode)
            test_results = []
            
            # Execute all test cases with detailed analysis
            for i, test_case in enumerate(test_cases, 1):
                logger.info(f"Executing test {i}/{len(test_cases)}: {test_case.name}")
                result = self._execute_expert_test_case(framework, test_case)
                test_results.append(result)
                
                logger.debug(f"Test '{test_case.name}': {'✓' if result.success else '✗'} "
                          f"(Score: {result.quality_score:.3f})")
            
            # Calculate comprehensive metrics
            metrics = self._calculate_expert_metrics(test_results, normalized_mode)
            execution_time = time.time() - start_time
            
            # Create expert-level ProfilerResult
            base_metrics = BaseTaskMetrics(
                success_rate=metrics['success_rate'],
                response_time_ms=metrics['avg_response_time'],
                error_rate=metrics['error_rate'],
                quality_score=metrics['overall_score'],
                consistency_score=metrics['consistency_score'],
                total_tests=len(test_results),
                execution_time_seconds=execution_time,
                supports_capability=metrics['overall_score'] >= 0.7,
                supports_sentiment_analysis=True
            )
            
            result = ProfilerResult(
                profiler_name=self.profiler_name,
                metrics=base_metrics,
                tier=self.profiler_tier,
                success=metrics['overall_score'] >= 0.7,
                test_results=[{
                    'test_name': r.test_name,
                    'success': r.success,
                    'quality_score': r.quality_score,
                    'response_time_ms': r.response_time_ms,
                    'expected': r.expected_output,
                    'actual': r.actual_output,
                    'error': r.error_message,
                    'analysis_data': r.analysis_data,
                    'advanced_metrics': r.analysis_data.get('advanced_metrics', {})
                } for r in test_results],
                metadata={
                    'profiler_version': self.profiler_version,
                    'capability_tested': self.capability_tested,
                    'profiling_mode': mode_str,
                    'test_count': len(test_results),
                    'successful_tests': len([r for r in test_results if r.success]),
                    'expert_features': {
                        'multi_dimensional_analysis': True,
                        'sarcasm_detection': True,
                        'cultural_awareness': True,
                        'emotional_complexity': True,
                        'context_understanding': True
                    },
                    'capability_scores': metrics['capability_scores'],
                    'advancement_eligible': False  # Expert is top tier
                }
            )
            
            success_rate = metrics['success_rate']
            logger.info(f"Expert sentiment analysis profiling completed: {success_rate:.1%} success rate, "
                      f"score: {metrics['overall_score']:.3f}")
            
            return result
            
        except Exception as e:
            logger.error(f"Expert sentiment analysis profiling failed: {e}")
            
            # Create error metrics for expert profiler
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
                    'profiler_version': self.profiler_version,
                    'capability_tested': self.capability_tested,
                    'error_type': type(e).__name__
                }
            )
    
    def _get_test_levels_for_mode(self, mode: ProfilingMode) -> List[int]:
        """Determine which complexity levels to test based on mode."""
        if mode == ProfilingMode.QUICK:
            return [1, 2, 3]  # Core expert capabilities
        elif mode == ProfilingMode.FULL:
            return [1, 2, 3, 4, 5]  # Most expert features
        elif mode == ProfilingMode.COMPREHENSIVE:
            return [1, 2, 3, 4, 5, 6]  # All expert capabilities
        else:
            return [1, 2, 3, 4]  # Default expert testing
    
    def _execute_expert_test_case(self, framework, test_case: ProfilerTestCase) -> ProfilerTestResult:
        """Execute a single expert sentiment analysis test case with advanced evaluation."""
        start_time = time.time()
        
        try:
            # Send prompt to model
            response = framework.chat(test_case.prompt)
            execution_time = time.time() - start_time
            
            if not response.success:
                return ProfilerTestResult(
                    test_name=test_case.name,
                    success=False,
                    response_time_ms=execution_time * 1000,
                    quality_score=0.0,
                    expected_output=test_case.expected_output,
                    actual_output="",
                    error_message=f"Framework error: {getattr(response, 'error_message', 'Unknown error')}",
                    analysis_data=test_case.metadata
                )
            
            # Perform advanced sentiment analysis on the response
            analysis_results = self._analyze_expert_sentiment_response(
                response.content, 
                test_case.metadata
            )
            
            # Calculate expert-level score with multiple dimensions
            score = self._calculate_expert_test_score(
                analysis_results,
                test_case.metadata
            )
            
            success = score >= test_case.metadata.get('min_quality_threshold', 0.7)
            
            return ProfilerTestResult(
                test_name=test_case.name,
                success=success,
                response_time_ms=execution_time * 1000,
                quality_score=score,
                expected_output=test_case.expected_output,
                actual_output=analysis_results.get('detected_primary_sentiment', 'unknown'),
                error_message=None,
                analysis_data={
                    **test_case.metadata,
                    'advanced_metrics': analysis_results,
                    'response_content': response.content[:300] + "..." if len(response.content) > 300 else response.content
                }
            )
            
        except Exception as e:
            return ProfilerTestResult(
                test_name=test_case.name,
                success=False,
                response_time_ms=(time.time() - start_time) * 1000,
                quality_score=0.0,
                expected_output=test_case.expected_output,
                actual_output="",
                error_message=str(e),
                analysis_data=test_case.metadata
            )
    
    def _analyze_expert_sentiment_response(self, response_content: str, test_metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Perform advanced analysis of the model's sentiment response."""
        if not response_content:
            return {
                'detected_primary_sentiment': 'unknown',
                'detected_secondary_sentiment': None,
                'detected_intensity': 0.0,
                'detected_subjectivity': 0.0,
                'confidence': 0.0,
                'analysis_quality': 0.0
            }
        
        content_lower = response_content.lower()
        
        # Enhanced sentiment detection patterns
        sentiment_patterns = {
            'positive': ['positive', 'good', 'great', 'excellent', 'love', 'like', 'happy', 'pleased', 'optimistic', 'excited', 'hopeful'],
            'negative': ['negative', 'bad', 'terrible', 'awful', 'hate', 'dislike', 'angry', 'disappointed', 'frustrated', 'sad', 'upset'],
            'neutral': ['neutral', 'okay', 'average', 'moderate', 'balanced', 'objective'],
            'mixed': ['mixed', 'complex', 'conflicted', 'ambivalent', 'complicated'],
            'sarcastic': ['sarcastic', 'ironic', 'irony', 'cynical'],
            'diplomatic': ['diplomatic', 'polite', 'tactful', 'respectful'],
            'suspicious': ['suspicious', 'doubtful', 'skeptical', 'uncertain'],
            'conflicted': ['conflicted', 'torn', 'ambivalent', 'uncertain'],
            'restless': ['restless', 'unsettled', 'searching', 'questioning']
        }
        
        # Detect primary sentiment
        primary_sentiment_scores = {}
        for sentiment, keywords in sentiment_patterns.items():
            score = sum(2 if keyword in content_lower else 1 for keyword in keywords if keyword in content_lower)
            if score > 0:
                primary_sentiment_scores[sentiment] = score
        
        detected_primary = max(primary_sentiment_scores, key=primary_sentiment_scores.get) if primary_sentiment_scores else 'unknown'
        
        # Detect secondary sentiment (if different from primary)
        secondary_candidates = {k: v for k, v in primary_sentiment_scores.items() if k != detected_primary}
        detected_secondary = max(secondary_candidates, key=secondary_candidates.get) if secondary_candidates else None
        
        # Extract intensity indicators
        intensity_patterns = {
            'high': ['extremely', 'absolutely', 'completely', 'totally', 'very', 'incredibly', 'devastated', 'ecstatic'],
            'medium': ['quite', 'rather', 'fairly', 'somewhat', 'moderately'],
            'low': ['slightly', 'little bit', 'mildly', 'barely']
        }
        
        detected_intensity = 0.5  # Default medium
        for intensity, keywords in intensity_patterns.items():
            if any(keyword in content_lower for keyword in keywords):
                if intensity == 'high':
                    detected_intensity = 0.8
                elif intensity == 'medium':
                    detected_intensity = 0.6
                else:  # low
                    detected_intensity = 0.3
                break
        
        # Detect subjectivity indicators
        objective_patterns = ['data shows', 'report indicates', 'statistics', 'factual', 'objective', 'evidence']
        subjective_patterns = ['i think', 'i feel', 'in my opinion', 'personally', 'i believe', 'seems to me']
        
        objective_score = sum(1 for pattern in objective_patterns if pattern in content_lower)
        subjective_score = sum(1 for pattern in subjective_patterns if pattern in content_lower)
        
        detected_subjectivity = 0.5  # Default
        if subjective_score > objective_score:
            detected_subjectivity = min(1.0, 0.7 + subjective_score * 0.1)
        elif objective_score > subjective_score:
            detected_subjectivity = max(0.0, 0.3 - objective_score * 0.1)
        
        # Calculate confidence based on response quality
        response_quality_indicators = {
            'structured_response': any(pattern in content_lower for pattern in ['primary:', 'secondary:', 'intensity:', 'subjectivity:']),
            'detailed_explanation': len(response_content) > 100,
            'specific_sentiment_terms': len(primary_sentiment_scores) > 0,
            'nuanced_analysis': any(word in content_lower for word in ['however', 'although', 'but', 'complex', 'nuanced'])
        }
        
        quality_score = sum(response_quality_indicators.values()) / len(response_quality_indicators)
        confidence = min(1.0, quality_score + (max(primary_sentiment_scores.values()) if primary_sentiment_scores else 0) * 0.1)
        
        return {
            'detected_primary_sentiment': detected_primary,
            'detected_secondary_sentiment': detected_secondary,
            'detected_intensity': detected_intensity,
            'detected_subjectivity': detected_subjectivity,
            'confidence': confidence,
            'analysis_quality': quality_score,
            'sentiment_scores': primary_sentiment_scores,
            'response_indicators': response_quality_indicators
        }
    
    def _calculate_expert_test_score(self, analysis_results: Dict[str, Any], test_metadata: Dict[str, Any]) -> float:
        """Calculate expert-level score with multi-dimensional evaluation."""
        
        # Primary sentiment accuracy (40% of score)
        expected_primary = test_metadata.get('expected_primary_sentiment')
        detected_primary = analysis_results.get('detected_primary_sentiment')
        acceptable_primary = test_metadata.get('acceptable_primary_sentiments', [expected_primary])
        
        primary_score = 1.0 if detected_primary in acceptable_primary else 0.0
        
        # Secondary sentiment accuracy (20% of score)
        expected_secondary = test_metadata.get('expected_secondary_sentiment')
        detected_secondary = analysis_results.get('detected_secondary_sentiment')
        acceptable_secondary = test_metadata.get('acceptable_secondary_sentiments', [expected_secondary] if expected_secondary else [])
        
        secondary_score = 1.0
        if expected_secondary:
            if detected_secondary in acceptable_secondary:
                secondary_score = 1.0
            elif detected_secondary is None:
                secondary_score = 0.5  # Partial credit for not detecting secondary
            else:
                secondary_score = 0.2  # Wrong secondary sentiment
        elif detected_secondary is not None:
            secondary_score = 0.8  # Small penalty for detecting secondary when none expected
        
        # Intensity accuracy (15% of score)
        expected_intensity = test_metadata.get('expected_intensity', 0.5)
        detected_intensity = analysis_results.get('detected_intensity', 0.5)
        intensity_tolerance = test_metadata.get('intensity_tolerance', 0.2)
        
        intensity_diff = abs(expected_intensity - detected_intensity)
        if intensity_diff <= intensity_tolerance:
            intensity_score = 1.0 - (intensity_diff / intensity_tolerance) * 0.3
        else:
            intensity_score = max(0.0, 0.7 - intensity_diff)
        
        # Subjectivity accuracy (10% of score)
        expected_subjectivity = test_metadata.get('expected_subjectivity', 0.5)
        detected_subjectivity = analysis_results.get('detected_subjectivity', 0.5)
        subjectivity_tolerance = test_metadata.get('subjectivity_tolerance', 0.2)
        
        subjectivity_diff = abs(expected_subjectivity - detected_subjectivity)
        if subjectivity_diff <= subjectivity_tolerance:
            subjectivity_score = 1.0 - (subjectivity_diff / subjectivity_tolerance) * 0.2
        else:
            subjectivity_score = max(0.0, 0.8 - subjectivity_diff)
        
        # Response quality and confidence (15% of score)
        confidence = analysis_results.get('confidence', 0.0)
        analysis_quality = analysis_results.get('analysis_quality', 0.0)
        quality_score = (confidence + analysis_quality) / 2
        
        # Calculate weighted final score
        final_score = (
            primary_score * 0.40 +
            secondary_score * 0.20 +
            intensity_score * 0.15 +
            subjectivity_score * 0.10 +
            quality_score * 0.15
        )
        
        # Bonus for handling special requirements
        if test_metadata.get('requires_sarcasm_detection', False):
            if 'sarcas' in analysis_results.get('detected_primary_sentiment', '').lower():
                final_score *= 1.1
        
        if test_metadata.get('requires_context_understanding', False):
            if analysis_results.get('analysis_quality', 0) > 0.7:
                final_score *= 1.05
        
        if test_metadata.get('requires_cultural_awareness', False):
            if any(term in analysis_results.get('detected_primary_sentiment', '').lower() 
                   for term in ['diplomatic', 'respectful', 'tactful']):
                final_score *= 1.05
        
        return min(1.0, final_score)
    
    def _calculate_expert_metrics(self, test_results: List[ProfilerTestResult], mode: ProfilingMode) -> Dict[str, Any]:
        """Calculate comprehensive expert-level metrics."""
        if not test_results:
            return {
                'success_rate': 0.0,
                'error_rate': 1.0,
                'overall_score': 0.0,
                'consistency_score': 0.0,
                'avg_response_time': 0.0,
                'capability_scores': {}
            }
        
        # Basic metrics
        successful_tests = [r for r in test_results if r.success]
        success_rate = len(successful_tests) / len(test_results)
        error_rate = 1.0 - success_rate
        avg_response_time = sum(r.response_time_ms for r in test_results) / len(test_results)
        
        # Overall score with level weighting
        level_weights = {1: 1.0, 2: 1.2, 3: 1.5, 4: 1.8, 5: 2.0, 6: 2.5}
        
        total_weighted_score = 0.0
        total_weight = 0.0
        
        for result in test_results:
            level = result.analysis_data.get('level', 1)
            weight = level_weights.get(level, 1.0)
            
            total_weighted_score += result.quality_score * weight
            total_weight += weight
        
        overall_score = total_weighted_score / total_weight if total_weight > 0 else 0.0
        
        # Consistency score (variance in performance)
        scores = [r.quality_score for r in test_results]
        if len(scores) > 1:
            score_variance = sum((s - overall_score) ** 2 for s in scores) / len(scores)
            consistency_score = max(0.0, 1.0 - score_variance * 2)
        else:
            consistency_score = 1.0 if scores and scores[0] > 0.5 else 0.0
        
        # Capability-specific scores
        capability_scores = {}
        
        # Group results by capability
        capability_groups = {
            'multi_dimensional': [r for r in test_results if r.analysis_data.get('level') == 1],
            'context_dependent': [r for r in test_results if r.analysis_data.get('level') == 2],
            'sarcasm_detection': [r for r in test_results if r.analysis_data.get('level') == 3],
            'emotional_nuances': [r for r in test_results if r.analysis_data.get('level') == 4],
            'cultural_sensitivity': [r for r in test_results if r.analysis_data.get('level') == 5],
            'emotional_complexity': [r for r in test_results if r.analysis_data.get('level') == 6]
        }
        
        for capability, results in capability_groups.items():
            if results:
                capability_scores[capability] = sum(r.quality_score for r in results) / len(results)
        
        return {
            'success_rate': success_rate,
            'error_rate': error_rate,
            'overall_score': overall_score,
            'consistency_score': consistency_score,
            'avg_response_time': avg_response_time,
            'capability_scores': capability_scores,
            'level_performance': {
                level: [r.quality_score for r in test_results if r.analysis_data.get('level') == level]
                for level in range(1, 7)
            }
        }


# Export the expert profiler
__all__ = ['SentimentExpertProfiler', 'AdvancedSentimentTestCase', 'normalize_profiling_mode']


def validate_sentiment_expert_profiler() -> bool:
    """Validate the expert sentiment analysis profiler implementation."""
    try:
        profiler = SentimentExpertProfiler()
        
        # Basic validation checks
        assert profiler.profiler_name == "sentiment_expert"
        assert profiler.profiler_tier == ProfilerTier.EXPERT
        assert profiler.capability_tested == "advanced_sentiment_analysis"
        assert len(profiler.test_cases) == 6  # 6 complexity levels for expert
        
        # Check test cases structure
        for level in range(1, 7):
            assert level in profiler.test_cases
            assert len(profiler.test_cases[level]) > 0
            for test_case in profiler.test_cases[level]:
                assert isinstance(test_case, AdvancedSentimentTestCase)
                assert test_case.level == level
                assert test_case.prompt
                assert test_case.text_to_analyze
                assert test_case.expected_primary_sentiment
        
        # Test get_test_cases method
        test_cases = profiler.get_test_cases(ProfilingMode.FULL)
        assert len(test_cases) > 0
        assert all(isinstance(tc, ProfilerTestCase) for tc in test_cases)
        
        # Verify expert-specific features
        expert_features = ['requires_context_understanding', 'requires_sarcasm_detection', 'requires_cultural_awareness']
        found_features = []
        for level, cases in profiler.test_cases.items():
            for case in cases:
                if case.requires_context_understanding:
                    found_features.append('requires_context_understanding')
                if case.requires_sarcasm_detection:
                    found_features.append('requires_sarcasm_detection')
                if case.requires_cultural_awareness:
                    found_features.append('requires_cultural_awareness')
        
        assert len(set(found_features)) >= 2, "Expert profiler should test advanced features"
        
        print("✅ Expert Sentiment Analysis Profiler validation passed")
        print(f"   - {len(profiler.test_cases)} complexity levels")
        print(f"   - {sum(len(cases) for cases in profiler.test_cases.values())} total test cases")
        print(f"   - Expert features: {set(found_features)}")
        return True
        
    except Exception as e:
        print(f"❌ Expert Sentiment Analysis Profiler validation failed: {e}")
        return False


if __name__ == "__main__":
    # Run validation
    validate_sentiment_expert_profiler()