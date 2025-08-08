#!/usr/bin/env python3
"""
integrated_gguf_profiler.py - GGUF Model Profiler with Full Framework Integration

This enhanced version properly leverages the existing GGUF Framework components:
- Uses unified_discovery.py for intelligent model discovery
- Uses model_loader.py for robust model loading
- Integrates with the complete profiling system
- Leverages framework configuration management

Key Improvements:
- Proper framework component integration
- Advanced model discovery with caching
- Robust model loading with error handling
- Framework-native profiler discovery
- Configuration-driven operation
- Enhanced reporting with framework metadata

Author: GGUF Framework Project
Version: 2.0.0 (Framework Integrated)
"""

import sys
import os
import argparse
import json
import time
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
from datetime import datetime
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import tempfile

# Add project paths
sys.path.insert(0, "O:/SPPE/Analytics/Scripts")
import setup_paths

# GGUF Framework imports - properly integrated
try:
    # Core framework components
    from llm.gguf.gguf_types import GGUFResponse, ModelInfo, ProfilerResult, BaseTaskMetrics
    from llm.gguf.exceptions import GGUFError, ErrorStrategy, handle_error
    
    # Model management components
    from llm.gguf.model_loader import ModelLoader, validate_model_loader, create_model_loader
    from llm.gguf.unified_discovery import (
        UnifiedDiscovery, discover_models, discover_profilers, 
        create_unified_discovery, DiscoveryConfig
    )
    
    # Configuration management
    try:
        from llm.gguf.config import load_config, get_default_config
        CONFIG_AVAILABLE = True
    except ImportError:
        CONFIG_AVAILABLE = False
    
    # Profiling system components
    from llm.gguf.model_profiling.base_profiler import ProfilingMode, ProfilerTier
    from llm.gguf.model_profiling.profile_storage import ProfileStorage
    
    # Import available profilers dynamically
    available_profilers = {}
    try:
        from llm.gguf.model_profiling.profilers.basic.sentiment_basic_profiler import SentimentBasicProfiler
        available_profilers['sentiment_basic'] = SentimentBasicProfiler
    except ImportError:
        pass
    
    try:
        from llm.gguf.model_profiling.profilers.basic.json_basic_profiler import JSONBasicProfiler
        available_profilers['json_basic'] = JSONBasicProfiler
    except ImportError:
        pass
    
    try:
        from llm.gguf.model_profiling.profilers.basic.code_basic_profiler import CodeBasicProfiler
        available_profilers['code_basic'] = CodeBasicProfiler
    except ImportError:
        pass
    
    FRAMEWORK_AVAILABLE = True
    print(f"✅ GGUF Framework loaded successfully ({len(available_profilers)} profilers available)")
    
except ImportError as e:
    print(f"⚠️  GGUF Framework not available: {e}")
    print("Using mock implementations for demonstration...")
    FRAMEWORK_AVAILABLE = False
    available_profilers = {}

# Configure logging
def setup_logging(level=logging.INFO, log_file=None):
    """Setup logging configuration."""
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers
    )
    
    # Reduce noise from other modules
    logging.getLogger('llama_cpp').setLevel(logging.WARNING)
    logging.getLogger('llm.gguf').setLevel(logging.INFO)


@dataclass
class IntegratedProfilingConfig:
    """Enhanced configuration using framework components."""
    # Input sources
    models_dir: Optional[str] = None
    single_model: Optional[str] = None
    discovery_config: Optional[Dict[str, Any]] = None
    
    # Profiling options
    profiling_mode: str = "full"  # quick, full, comprehensive
    enabled_profilers: Optional[List[str]] = None  # None = all available
    advancement_threshold: float = 0.7
    
    # Processing options
    parallel_models: int = 1
    timeout_per_model: int = 300
    max_models: Optional[int] = None
    
    # Output options
    output_dir: str = "./integrated_profiling_results"
    export_formats: List[str] = None
    include_framework_metadata: bool = True
    
    # Framework integration options
    use_framework_discovery: bool = True
    use_framework_loader: bool = True
    enable_caching: bool = True
    validate_models: bool = True
    
    def __post_init__(self):
        if self.export_formats is None:
            self.export_formats = ["json", "html"]
        if self.enabled_profilers is None:
            self.enabled_profilers = []  # Will be populated with all available


@dataclass 
class IntegratedModelResult:
    """Enhanced model profiling result with framework integration."""
    # Basic model info
    model_info: ModelInfo
    profiling_session_id: str
    
    # Profiling results
    profiler_results: Dict[str, ProfilerResult]
    overall_score: float
    advancement_summary: Dict[str, bool]
    
    # Framework metadata
    discovery_metadata: Dict[str, Any]
    loader_metadata: Dict[str, Any]
    framework_version: str
    
    # Execution info
    profiling_start_time: str
    profiling_duration_seconds: float
    success: bool
    error_messages: List[str] = None
    
    def __post_init__(self):
        if self.error_messages is None:
            self.error_messages = []


class IntegratedGGUFProfiler:
    """Enhanced GGUF profiler using full framework integration."""
    
    def __init__(self, config: IntegratedProfilingConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.session_id = f"integrated_profile_{int(time.time())}"
        
        # Setup output directory
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize framework components
        self._initialize_framework_components()
        
        # Results storage
        self.results: List[IntegratedModelResult] = []
        self.profile_storage = None
    
    def _initialize_framework_components(self):
        """Initialize framework components with proper integration."""
        self.logger.info("Initializing integrated framework components...")
        
        if FRAMEWORK_AVAILABLE:
            self._initialize_real_components()
        else:
            self._initialize_mock_components()

    def _initialize_real_components(self):
        """Initialize real framework components."""
        self.logger.info("Using integrated GGUF Framework components")
        
        # Import the main framework
        from llm.gguf.gguf_framework_main import GGUFFramework
        
        # Create framework config that DOESN'T auto-load a model
        framework_config = {
            'error_strategy': ErrorStrategy.GRACEFUL,
            'auto_load_model': False,  # CRITICAL: Don't auto-load a model
            'preset': 'general_chat',
            'model_loader': {
                'max_tokens': 1000,
                'temperature': 0.7,
                'context_size': 4096
            }
        }
        
        # Create the framework without auto-loading a model
        self.framework = GGUFFramework(
            preset='general_chat',
            auto_load_model=False,  # Don't load a model during init
            **framework_config
        )
        self.logger.info("✅ Full GGUF Framework initialized (no auto-load)")
        
        # Initialize unified discovery
        discovery_config_dict = self.config.discovery_config or {}
        if self.config.models_dir:
            discovery_config_dict['model_search_paths'] = [self.config.models_dir]
        
        discovery_config_dict.update({
            'max_models': self.config.max_models,
            'enable_caching': self.config.enable_caching,
            'validate_models': self.config.validate_models
        })
        
        self.discovery = create_unified_discovery(discovery_config_dict)
        self.logger.info(f"✅ Unified discovery initialized with caching: {self.config.enable_caching}")
        
        # Initialize profilers
        self._initialize_profilers()
        
        # Initialize profile storage
        try:
            storage_dir = self.output_dir / "profiles"
            storage_dir.mkdir(exist_ok=True)
            self.profile_storage = ProfileStorage(str(storage_dir))
            self.logger.info("✅ Profile storage initialized")
        except Exception as e:
            self.logger.warning(f"Profile storage initialization failed: {e}")


    def _initialize_real_components(self):
        """Initialize real framework components."""
        self.logger.info("Using integrated GGUF Framework components")
        
        # Import the main framework
        from llm.gguf.gguf_framework import GGUFFramework
        
        # Create a proper framework instance instead of just a model loader
        framework_config = {
            'error_strategy': ErrorStrategy.GRACEFUL,
            'model_loader': {
                'max_tokens': 1000,
                'temperature': 0.7,
                'context_size': 4096
            }
        }
        
        # Create the full framework (not just ModelLoader)
        self.framework = GGUFFramework(config=framework_config)
        self.logger.info("✅ Full GGUF Framework initialized")
        
        # Initialize unified discovery (you can keep this for model discovery)
        discovery_config_dict = self.config.discovery_config or {}
        if self.config.models_dir:
            discovery_config_dict['model_search_paths'] = [self.config.models_dir]
        
        discovery_config_dict.update({
            'max_models': self.config.max_models,
            'enable_caching': self.config.enable_caching,
            'validate_models': self.config.validate_models
        })
        
        self.discovery = create_unified_discovery(discovery_config_dict)
        self.logger.info(f"✅ Unified discovery initialized with caching: {self.config.enable_caching}")
        
        # Initialize profilers
        self._initialize_profilers()
        
        # Initialize profile storage
        try:
            storage_dir = self.output_dir / "profiles"
            storage_dir.mkdir(exist_ok=True)
            self.profile_storage = ProfileStorage(str(storage_dir))
            self.logger.info("✅ Profile storage initialized")
        except Exception as e:
            self.logger.warning(f"Profile storage initialization failed: {e}")



    def _initialize_mock_components(self):
        """Initialize mock components for demonstration."""
        self.logger.info("Using mock components for demonstration")
        
        # Mock discovery
        self.discovery = type('MockDiscovery', (), {
            'find_models': lambda self, root_dir=None: self._mock_discover_models(root_dir),
            'find_profilers': lambda self: [],
            'get_discovery_stats': lambda self: {'models_found': 0, 'cache_hits': 0}
        })()
        
        # Mock loader
        self.model_loader = self._create_mock_loader()
        
        # Mock profilers
        self._initialize_mock_profilers()
    
    def _mock_discover_models(self, root_dir=None):
        """Mock model discovery."""
        search_dir = Path(root_dir) if root_dir else Path(self.config.models_dir or ".")
        
        models = []
        if search_dir.exists():
            for pattern in ["*.gguf", "*.GGUF"]:
                for model_path in search_dir.rglob(pattern):
                    # Create mock ModelInfo
                    model_info = type('MockModelInfo', (), {
                        'name': model_path.name,
                        'path': str(model_path),
                        'size_mb': model_path.stat().st_size / (1024 * 1024),
                        'model_id': model_path.stem,
                        'extension': model_path.suffix,
                        'last_modified': datetime.fromtimestamp(model_path.stat().st_mtime).isoformat()
                    })()
                    models.append(model_info)
        
        return models
    
    def _create_mock_loader(self):
        """Create mock model loader."""
        return type('MockLoader', (), {
            'load_model': lambda self, path: True,
            'unload_model': lambda self: None,
            'chat': lambda self, message, **kwargs: type('MockResponse', (), {
                'response': f"Mock response to: {message[:50]}...",
                'success': True,
                'execution_time_ms': 100
            })(),
            'is_loaded': True,
            'get_model_info': lambda self: {'status': 'mock_loaded'}
        })()
    
    def _initialize_profilers(self):
        """Initialize real profilers."""
        self.profilers = {}
        
        # Use enabled profilers from config, or all available
        enabled = self.config.enabled_profilers or list(available_profilers.keys())
        
        for profiler_name in enabled:
            if profiler_name in available_profilers:
                try:
                    profiler_class = available_profilers[profiler_name]
                    profiler_instance = profiler_class()
                    self.profilers[profiler_name] = profiler_instance
                    self.logger.info(f"✅ Initialized {profiler_name} profiler")
                except Exception as e:
                    self.logger.error(f"Failed to initialize {profiler_name}: {e}")
            else:
                self.logger.warning(f"Profiler not available: {profiler_name}")
        
        self.logger.info(f"Initialized {len(self.profilers)} profilers: {list(self.profilers.keys())}")
    
    def _initialize_mock_profilers(self):
        """Initialize mock profilers."""
        mock_profilers = ['sentiment_basic', 'json_basic', 'code_basic', 'categorization_basic']
        self.profilers = {}
        
        for name in mock_profilers:
            self.profilers[name] = type('MockProfiler', (), {
                'profiler_name': name,
                'profiler_tier': ProfilerTier.BASIC if 'basic' in name else ProfilerTier.EXPERT,
                'profile_model': lambda self, framework, mode=None: type('MockResult', (), {
                    'profiler_name': name,
                    'success': True,
                    'overall_score': 0.75 + (hash(name) % 20) / 100,  # Varied scores
                    'execution_time_seconds': 2.0,
                    'tier': ProfilerTier.BASIC,
                    'metadata': {'tests_run': 5, 'mock': True}
                })()
            })()
    
    def discover_models(self) -> List[ModelInfo]:
        """Discover models using unified discovery system."""
        self.logger.info("Starting intelligent model discovery...")
        
        if self.config.single_model:
            # Single model mode
            model_path = Path(self.config.single_model)
            if not model_path.exists():
                self.logger.error(f"Single model not found: {model_path}")
                return []
            
            # Create ModelInfo for single model
            if FRAMEWORK_AVAILABLE:
                # Use framework to get model info
                discovered = self.discovery.get_model_by_path(str(model_path))
                if discovered:
                    return [discovered]
            
            # Fallback: create basic ModelInfo
            model_info = type('ModelInfo', (), {
                'name': model_path.name,
                'path': str(model_path),
                'size_mb': model_path.stat().st_size / (1024 * 1024),
                'model_id': model_path.stem
            })()
            return [model_info]
        
        elif self.config.models_dir:
            # Directory discovery mode
            models = self.discovery.find_models(root_dir=self.config.models_dir)
            self.logger.info(f"Discovered {len(models)} models using unified discovery")
            
            # Apply max_models limit
            if self.config.max_models and len(models) > self.config.max_models:
                models = models[:self.config.max_models]
                self.logger.info(f"Limited to {self.config.max_models} models")
            
            return models
        
        else:
            # Use default discovery paths
            models = self.discovery.find_models()
            self.logger.info(f"Discovered {len(models)} models from default paths")
            return models
    
    def profile_single_model(self, model_info: ModelInfo) -> IntegratedModelResult:
        """Profile a single model with full framework integration."""
        self.logger.info(f"Profiling model: {model_info.name}")
        
        start_time = time.time()
        profiler_results = {}
        error_messages = []
        advancement_summary = {}
        
        # Framework metadata
        discovery_metadata = {
            'discovery_method': 'unified_discovery',
            'model_validation': self.config.validate_models,
            'cache_used': self.config.enable_caching
        }
        
        loader_metadata = {
            'loader_type': 'framework_integrated',
            'error_strategy': 'graceful'
        }
        
        try:
            # FIRST: Ensure any existing model is unloaded
            try:
                if hasattr(self.framework, 'model_loader') and hasattr(self.framework.model_loader, 'is_loaded'):
                    if self.framework.model_loader.is_loaded:
                        self.logger.info("Unloading previously loaded model...")
                        self.framework.model_loader.unload_model()
            except Exception as e:
                self.logger.warning(f"Failed to unload previous model: {e}")
            
            # THEN: Load the new model
            self.logger.info(f"Loading model with GGUF Framework: {model_info.name}")
            
            if not self.framework.load_model(model_info.path):
                raise RuntimeError(f"Failed to load model: {model_info.path}")
            
            loader_metadata['load_success'] = True
            loader_metadata['load_time'] = time.time() - start_time
            
            # Verify model is ready
            if not self.framework.is_ready():
                raise RuntimeError("Framework not ready after model load")
            
            # Run profilers with the framework
            for profiler_name, profiler in self.profilers.items():
                try:
                    self.logger.info(f"  Running {profiler_name} profiler...")
                    
                    # Pass the framework directly
                    result = profiler.profile_model(self.framework)
                    
                    if result and result.success:
                        profiler_results[profiler_name] = result
                        
                        # Check advancement eligibility
                        advancement_summary[profiler_name] = result.metrics.quality_score >= self.config.advancement_threshold
                        
                        self.logger.info(f"  ✅ {profiler_name}: {result.metrics.quality_score:.3f}")
                    else:
                        error_msg = f"Profiler {profiler_name} failed"
                        if result and hasattr(result, 'error_message'):
                            error_msg += f": {result.error_message}"
                        error_messages.append(error_msg)
                        self.logger.error(f"  ❌ {error_msg}")
                        
                except Exception as e:
                    error_msg = f"Profiler {profiler_name} failed: {e}"
                    error_messages.append(error_msg)
                    self.logger.error(f"  ❌ {error_msg}")
            
            # Calculate overall metrics
            overall_score = sum(r.metrics.quality_score for r in profiler_results.values()) / len(profiler_results) if profiler_results else 0.0
            success = len(profiler_results) > 0 and len(error_messages) < len(self.profilers)
            
        except Exception as e:
            error_msg = f"Model profiling failed: {e}"
            self.logger.error(error_msg)
            error_messages.append(error_msg)
            success = False
            overall_score = 0.0
            loader_metadata['load_success'] = False
        
        finally:
            # ALWAYS unload the model to free resources
            try:
                if hasattr(self.framework, 'model_loader') and hasattr(self.framework.model_loader, 'unload_model'):
                    self.framework.model_loader.unload_model()
                    self.logger.debug("Model unloaded successfully")
            except Exception as e:
                self.logger.warning(f"Failed to unload model: {e}")
        
        # Create integrated result
        duration = time.time() - start_time
        result = IntegratedModelResult(
            model_info=model_info,
            profiling_session_id=self.session_id,
            profiler_results=profiler_results,
            overall_score=overall_score,
            advancement_summary=advancement_summary,
            discovery_metadata=discovery_metadata,
            loader_metadata=loader_metadata,
            framework_version="2.0.0",
            profiling_start_time=datetime.now().isoformat(),
            profiling_duration_seconds=duration,
            success=success,
            error_messages=error_messages
        )
        
        self.logger.info(f"Completed {model_info.name} in {duration:.1f}s (Score: {overall_score:.3f})")
        return result 
    
    
    def _extract_quality_score(self, profiler_result) -> float:
        """Extract quality score from profiler result."""
        if hasattr(profiler_result, 'overall_score'):
            return profiler_result.overall_score
        elif hasattr(profiler_result, 'metrics') and hasattr(profiler_result.metrics, 'quality_score'):
            return profiler_result.metrics.quality_score
        elif hasattr(profiler_result, 'quality_score'):
            return profiler_result.quality_score
        else:
            return 0.5  # Default fallback
    
    def profile_all_models(self) -> List[IntegratedModelResult]:
        """Profile all discovered models with framework integration."""
        models = self.discover_models()
        if not models:
            self.logger.error("No models discovered for profiling")
            return []
        
        self.logger.info(f"Starting integrated profiling session: {self.session_id}")
        self.logger.info(f"Profiling {len(models)} models with {len(self.profilers)} profilers")
        
        # Get discovery stats if available
        try:
            discovery_stats = self.discovery.get_discovery_stats()
            self.logger.info(f"Discovery stats: {discovery_stats}")
        except:
            pass
        
        results = []
        
        if self.config.parallel_models > 1:
            # Parallel processing
            self.logger.info(f"Using parallel processing: {self.config.parallel_models} workers")
            with ThreadPoolExecutor(max_workers=self.config.parallel_models) as executor:
                future_to_model = {
                    executor.submit(self.profile_single_model, model): model 
                    for model in models
                }
                
                for future in as_completed(future_to_model, timeout=self.config.timeout_per_model):
                    model = future_to_model[future]
                    try:
                        result = future.result()
                        results.append(result)
                        self._save_intermediate_result(result)
                    except Exception as e:
                        self.logger.error(f"Failed to profile {model.name}: {e}")
        else:
            # Sequential processing
            for i, model in enumerate(models, 1):
                self.logger.info(f"Processing model {i}/{len(models)}: {model.name}")
                try:
                    result = self.profile_single_model(model)
                    results.append(result)
                    self._save_intermediate_result(result)
                except Exception as e:
                    self.logger.error(f"Failed to profile {model.name}: {e}")
        
        self.results = results
        self.logger.info(f"Integrated profiling session completed: {len(results)} models processed")
        
        return results
    
    def _save_intermediate_result(self, result: IntegratedModelResult):
        """Save intermediate result for resume capability."""
        intermediate_file = self.output_dir / f"{self.session_id}_intermediate.jsonl"
        
        # Convert result to serializable format
        result_dict = asdict(result)
        
        with open(intermediate_file, 'a') as f:
            f.write(json.dumps(result_dict, default=str) + '\n')
    
    def generate_integrated_report(self, results: List[IntegratedModelResult] = None) -> Dict[str, Any]:
        """Generate comprehensive report with framework integration details."""
        if results is None:
            results = self.results
        
        if not results:
            self.logger.warning("No results to generate report from")
            return {}
        
        successful_results = [r for r in results if r.success]
        failed_results = [r for r in results if not r.success]
        
        # Framework integration statistics
        framework_stats = {
            'framework_version': '2.0.0',
            'discovery_method': 'unified_discovery',
            'loader_method': 'framework_integrated',
            'profilers_used': list(self.profilers.keys()),
            'advancement_threshold': self.config.advancement_threshold,
            'caching_enabled': self.config.enable_caching,
            'validation_enabled': self.config.validate_models
        }
        
        # Model advancement analysis
        advancement_analysis = {}
        for profiler_name in self.profilers.keys():
            advanced_models = []
            for result in successful_results:
                if result.advancement_summary.get(profiler_name, False):
                    advanced_models.append(result.model_info.name)
            
            advancement_analysis[profiler_name] = {
                'eligible_for_expert': len(advanced_models),
                'advancement_rate': len(advanced_models) / len(successful_results) if successful_results else 0,
                'advanced_models': advanced_models
            }
        
        # Discovery performance analysis
        discovery_performance = {
            'total_models_found': len(results),
            'average_model_size_mb': sum(r.model_info.size_mb for r in results) / len(results) if results else 0,
            'model_size_range': {
                'min_mb': min(r.model_info.size_mb for r in results) if results else 0,
                'max_mb': max(r.model_info.size_mb for r in results) if results else 0
            }
        }
        
        # Generate comprehensive report
        report = {
            'session_info': {
                'session_id': self.session_id,
                'profiling_timestamp': datetime.now().isoformat(),
                'config': asdict(self.config),
                'framework_integration': framework_stats
            },
            'overall_statistics': {
                'total_models': len(results),
                'successful_models': len(successful_results),
                'failed_models': len(failed_results),
                'success_rate': len(successful_results) / len(results) if results else 0,
                'average_score': sum(r.overall_score for r in successful_results) / len(successful_results) if successful_results else 0,
                'total_profiling_time': sum(r.profiling_duration_seconds for r in results),
                'average_profiling_time': sum(r.profiling_duration_seconds for r in results) / len(results) if results else 0
            },
            'model_rankings': [
                {
                    'rank': i + 1,
                    'model_name': result.model_info.name,
                    'model_id': result.model_info.model_id,
                    'overall_score': result.overall_score,
                    'model_size_mb': result.model_info.size_mb,
                    'profiling_duration': result.profiling_duration_seconds,
                    'advancement_summary': result.advancement_summary,
                    'profiler_scores': {
                        name: self._extract_quality_score(prof_result) 
                        for name, prof_result in result.profiler_results.items()
                    }
                }
                for i, result in enumerate(sorted(successful_results, key=lambda x: x.overall_score, reverse=True))
            ],
            'advancement_analysis': advancement_analysis,
            'discovery_performance': discovery_performance,
            'framework_metadata': {
                'components_used': {
                    'unified_discovery': FRAMEWORK_AVAILABLE,
                    'model_loader': FRAMEWORK_AVAILABLE,
                    'profile_storage': self.profile_storage is not None,
                    'profilers_count': len(self.profilers)
                },
                'integration_quality': 'full' if FRAMEWORK_AVAILABLE else 'mock'
            },
            'detailed_results': [asdict(result) for result in results],
            'failed_models': [
                {
                    'model_name': result.model_info.name,
                    'error_messages': result.error_messages
                }
                for result in failed_results
            ]
        }
        
        return report
    
    def export_results(self, report: Dict[str, Any] = None):
        """Export results with framework integration metadata."""
        if report is None:
            report = self.generate_integrated_report()
        
        if not report:
            self.logger.warning("No report to export")
            return
        
        for format_type in self.config.export_formats:
            if format_type == "json":
                self._export_integrated_json(report)
            elif format_type == "html":
                self._export_integrated_html(report)
            elif format_type == "csv":
                self._export_integrated_csv(report)
            else:
                self.logger.warning(f"Unknown export format: {format_type}")
    
    def _export_integrated_json(self, report: Dict[str, Any]):
        """Export integrated JSON report."""
        output_file = self.output_dir / f"{self.session_id}_integrated_report.json"
        
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        self.logger.info(f"Integrated JSON report exported to: {output_file}")
    
    def _export_integrated_html(self, report: Dict[str, Any]):
        """Export enhanced HTML report with framework integration details."""
        output_file = self.output_dir / f"{self.session_id}_integrated_report.html"
        
        html_content = self._generate_integrated_html_report(report)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        self.logger.info(f"Integrated HTML report exported to: {output_file}")
    
    def _export_integrated_csv(self, report: Dict[str, Any]):
        """Export enhanced CSV with framework integration data."""
        import csv
        
        output_file = self.output_dir / f"{self.session_id}_integrated_results.csv"
        
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # Enhanced header with framework data
            writer.writerow([
                'Rank', 'Model Name', 'Model ID', 'Overall Score', 'Size (MB)', 
                'Duration (s)', 'Advancement Count', 'Framework Integration',
                'Discovery Method', 'Loader Type'
            ])
            
            # Write enhanced data
            for ranking in report.get('model_rankings', []):
                advancement_count = sum(1 for advanced in ranking.get('advancement_summary', {}).values() if advanced)
                
                writer.writerow([
                    ranking['rank'],
                    ranking['model_name'],
                    ranking.get('model_id', ''),
                    f"{ranking['overall_score']:.3f}",
                    f"{ranking['model_size_mb']:.1f}",
                    f"{ranking['profiling_duration']:.1f}",
                    advancement_count,
                    report.get('framework_metadata', {}).get('integration_quality', 'unknown'),
                    'unified_discovery',
                    'framework_integrated'
                ])
        
        self.logger.info(f"Integrated CSV report exported to: {output_file}")
    
    def _generate_integrated_html_report(self, report: Dict[str, Any]) -> str:
        """Generate enhanced HTML report with framework integration details."""
        session_info = report.get('session_info', {})
        overall_stats = report.get('overall_statistics', {})
        model_rankings = report.get('model_rankings', [])
        advancement_analysis = report.get('advancement_analysis', {})
        framework_metadata = report.get('framework_metadata', {})
        
        html = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Integrated GGUF Model Profiling Report</title>
            <style>
                body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); min-height: 100vh; }}
                .container {{ max-width: 1400px; margin: 0 auto; background: white; padding: 30px; border-radius: 15px; box-shadow: 0 10px 30px rgba(0,0,0,0.2); }}
                .header {{ text-align: center; margin-bottom: 30px; padding: 20px; background: linear-gradient(45deg, #4CAF50, #45a049); color: white; border-radius: 10px; }}
                h1 {{ margin: 0; font-size: 2.5em; text-shadow: 2px 2px 4px rgba(0,0,0,0.3); }}
                .subtitle {{ margin: 10px 0 0 0; opacity: 0.9; font-size: 1.1em; }}
                h2 {{ color: #333; border-bottom: 3px solid #4CAF50; padding-bottom: 10px; margin-top: 40px; }}
                .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; margin: 25px 0; }}
                .stat-card {{ background: linear-gradient(45deg, #f8f9fa, #e9ecef); padding: 20px; border-radius: 10px; text-align: center; border-left: 5px solid #4CAF50; transition: transform 0.3s; }}
                .stat-card:hover {{ transform: translateY(-5px); box-shadow: 0 5px 15px rgba(0,0,0,0.1); }}
                .stat-value {{ font-size: 28px; font-weight: bold; color: #2196F3; margin-bottom: 5px; }}
                .stat-label {{ color: #666; font-size: 0.9em; }}
                .framework-info {{ background: #e8f5e8; padding: 20px; border-radius: 10px; margin: 20px 0; border-left: 5px solid #4CAF50; }}
                .integration-badge {{ display: inline-block; padding: 5px 12px; border-radius: 20px; font-size: 0.8em; font-weight: bold; margin: 2px; }}
                .integration-full {{ background: #4CAF50; color: white; }}
                .integration-partial {{ background: #FF9800; color: white; }}
                .integration-mock {{ background: #9E9E9E; color: white; }}
                table {{ width: 100%; border-collapse: collapse; margin: 25px 0; background: white; border-radius: 10px; overflow: hidden; box-shadow: 0 5px 15px rgba(0,0,0,0.1); }}
                th {{ background: linear-gradient(45deg, #4CAF50, #45a049); color: white; padding: 15px; text-align: left; font-weight: 600; }}
                td {{ padding: 12px 15px; border-bottom: 1px solid #f0f0f0; }}
                tr:hover {{ background-color: #f8f9fa; }}
                .score {{ padding: 6px 12px; border-radius: 20px; color: white; font-weight: bold; font-size: 0.9em; }}
                .score-excellent {{ background: linear-gradient(45deg, #4CAF50, #45a049); }}
                .score-good {{ background: linear-gradient(45deg, #2196F3, #1976D2); }}
                .score-moderate {{ background: linear-gradient(45deg, #FF9800, #F57C00); }}
                .score-poor {{ background: linear-gradient(45deg, #f44336, #d32f2f); }}
                .advancement-summary {{ font-size: 0.85em; }}
                .advancement-badge {{ display: inline-block; padding: 2px 6px; margin: 1px; border-radius: 10px; font-size: 0.7em; }}
                .advanced {{ background: #4CAF50; color: white; }}
                .not-advanced {{ background: #e0e0e0; color: #666; }}
                .footer {{ margin-top: 50px; padding: 20px; text-align: center; background: #f8f9fa; border-radius: 10px; color: #666; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🚀 Integrated GGUF Model Profiling Report</h1>
                    <div class="subtitle">Framework-Integrated Comprehensive Analysis</div>
                    <div class="subtitle">Session: {session_info.get('session_id', 'Unknown')} | Generated: {overall_stats.get('profiling_timestamp', 'Unknown')}</div>
                </div>
                
                <div class="framework-info">
                    <h3>🔧 Framework Integration Status</h3>
                    <p><strong>Integration Quality:</strong> 
                        <span class="integration-badge integration-{framework_metadata.get('integration_quality', 'unknown')}">
                            {framework_metadata.get('integration_quality', 'Unknown').upper()}
                        </span>
                    </p>
                    <p><strong>Components Used:</strong></p>
                    <ul style="margin: 10px 0;">
        """
        
        # Add component status
        components = framework_metadata.get('components_used', {})
        for component, status in components.items():
            status_icon = "✅" if status else "❌"
            html += f"<li>{status_icon} {component.replace('_', ' ').title()}: {'Available' if status else 'Not Available'}</li>"
        
        html += f"""
                    </ul>
                </div>
                
                <h2>📊 Overall Statistics</h2>
                <div class="stats-grid">
                    <div class="stat-card">
                        <div class="stat-value">{overall_stats.get('total_models', 0)}</div>
                        <div class="stat-label">Total Models</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-value">{overall_stats.get('successful_models', 0)}</div>
                        <div class="stat-label">Successfully Profiled</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-value">{overall_stats.get('success_rate', 0):.1%}</div>
                        <div class="stat-label">Success Rate</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-value">{overall_stats.get('average_score', 0):.3f}</div>
                        <div class="stat-label">Average Score</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-value">{overall_stats.get('total_profiling_time', 0):.1f}s</div>
                        <div class="stat-label">Total Time</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-value">{overall_stats.get('average_profiling_time', 0):.1f}s</div>
                        <div class="stat-label">Avg Time/Model</div>
                    </div>
                </div>
                
                <h2>🏆 Model Rankings with Framework Integration</h2>
                <table>
                    <thead>
                        <tr>
                            <th>Rank</th>
                            <th>Model Name</th>
                            <th>Overall Score</th>
                            <th>Size (MB)</th>
                            <th>Duration (s)</th>
                            <th>Expert Advancement</th>
                            <th>Profiler Scores</th>
                        </tr>
                    </thead>
                    <tbody>
        """
        
        # Add model rankings with detailed information
        for ranking in model_rankings[:15]:  # Show top 15
            score = ranking['overall_score']
            score_class = (
                "score-excellent" if score >= 0.8 else
                "score-good" if score >= 0.7 else
                "score-moderate" if score >= 0.6 else
                "score-poor"
            )
            
            # Build advancement summary
            advancement_summary = ranking.get('advancement_summary', {})
            advancement_badges = []
            for profiler, advanced in advancement_summary.items():
                badge_class = "advanced" if advanced else "not-advanced"
                profiler_short = profiler.replace('_basic', '').replace('_expert', '')[:4].upper()
                advancement_badges.append(f'<span class="advancement-badge {badge_class}">{profiler_short}</span>')
            
            advancement_html = ' '.join(advancement_badges) if advancement_badges else '<em>None</em>'
            
            # Build profiler scores
            profiler_scores = ranking.get('profiler_scores', {})
            score_html = []
            for profiler, prof_score in profiler_scores.items():
                prof_class = (
                    "score-excellent" if prof_score >= 0.8 else
                    "score-good" if prof_score >= 0.7 else
                    "score-moderate" if prof_score >= 0.6 else
                    "score-poor"
                )
                profiler_short = profiler.replace('_basic', '').replace('_expert', '')[:4].upper()
                score_html.append(f'<span class="score {prof_class}" style="font-size: 0.7em; margin: 1px;">{profiler_short}: {prof_score:.2f}</span>')
            
            scores_html = '<div style="font-size: 0.8em;">' + '<br>'.join(score_html) + '</div>' if score_html else '<em>None</em>'
            
            html += f"""
                        <tr>
                            <td><strong>{ranking['rank']}</strong></td>
                            <td><strong>{ranking['model_name']}</strong><br>
                                <small style="color: #666;">ID: {ranking.get('model_id', 'N/A')}</small></td>
                            <td><span class="score {score_class}">{score:.3f}</span></td>
                            <td>{ranking['model_size_mb']:.1f}</td>
                            <td>{ranking['profiling_duration']:.1f}</td>
                            <td><div class="advancement-summary">{advancement_html}</div></td>
                            <td>{scores_html}</td>
                        </tr>
            """
        
        html += """
                    </tbody>
                </table>
                
                <h2>🎯 Expert Advancement Analysis</h2>
                <table>
                    <thead>
                        <tr>
                            <th>Profiler</th>
                            <th>Models Eligible</th>
                            <th>Advancement Rate</th>
                            <th>Top Advanced Models</th>
                        </tr>
                    </thead>
                    <tbody>
        """
        
        # Add advancement analysis
        for profiler_name, analysis in advancement_analysis.items():
            advancement_rate = analysis.get('advancement_rate', 0)
            rate_class = (
                "score-excellent" if advancement_rate >= 0.7 else
                "score-good" if advancement_rate >= 0.5 else
                "score-moderate" if advancement_rate >= 0.3 else
                "score-poor"
            )
            
            top_models = analysis.get('advanced_models', [])[:3]  # Show top 3
            models_html = ', '.join(f'<strong>{model}</strong>' for model in top_models) if top_models else '<em>None</em>'
            
            html += f"""
                        <tr>
                            <td><strong>{profiler_name.replace('_', ' ').title()}</strong></td>
                            <td>{analysis.get('eligible_for_expert', 0)}</td>
                            <td><span class="score {rate_class}">{advancement_rate:.1%}</span></td>
                            <td>{models_html}</td>
                        </tr>
            """
        
        html += """
                    </tbody>
                </table>
                
                <h2>💡 Key Insights & Recommendations</h2>
                <div style="background: #f8f9fa; padding: 20px; border-radius: 10px; margin: 20px 0;">
        """
        
        # Generate intelligent insights
        success_rate = overall_stats.get('success_rate', 0)
        average_score = overall_stats.get('average_score', 0)
        
        if success_rate > 0.9:
            html += "<p>✅ <strong>Excellent Success Rate:</strong> Framework integration is working perfectly with high model compatibility.</p>"
        elif success_rate > 0.7:
            html += "<p>⚠️ <strong>Good Success Rate:</strong> Most models profiled successfully with minor compatibility issues.</p>"
        else:
            html += "<p>❌ <strong>Low Success Rate:</strong> Significant compatibility issues detected - check model formats and dependencies.</p>"
        
        if average_score > 0.75:
            html += "<p>🎯 <strong>High Performance Models:</strong> Your model collection shows strong capabilities across profilers.</p>"
        elif average_score > 0.6:
            html += "<p>📊 <strong>Moderate Performance:</strong> Models show adequate capabilities with room for optimization.</p>"
        else:
            html += "<p>🔧 <strong>Performance Concerns:</strong> Consider model fine-tuning or alternative architectures.</p>"
        
        # Framework-specific insights
        integration_quality = framework_metadata.get('integration_quality', 'unknown')
        if integration_quality == 'full':
            html += "<p>🚀 <strong>Full Framework Integration:</strong> All components working optimally for maximum profiling accuracy.</p>"
        elif integration_quality == 'partial':
            html += "<p>⚙️ <strong>Partial Integration:</strong> Some framework components unavailable - install missing dependencies for full functionality.</p>"
        else:
            html += "<p>🛠️ <strong>Mock Integration:</strong> Running in demonstration mode - install framework dependencies for real profiling.</p>"
        
        # Best performing capabilities
        if advancement_analysis:
            best_advancement = max(advancement_analysis.items(), key=lambda x: x[1].get('advancement_rate', 0))
            html += f"<p>🏆 <strong>Best Performing Capability:</strong> {best_advancement[0].replace('_', ' ').title()} (Advancement Rate: {best_advancement[1].get('advancement_rate', 0):.1%})</p>"
        
        html += """
                </div>
                
                <div class="footer">
                    <p><strong>🔬 Generated by Integrated GGUF Model Profiler</strong></p>
                    <p>Framework Version 2.0.0 | Full Framework Integration</p>
                    <p>Powered by Unified Discovery, Framework Model Loader, and Tiered Profiling System</p>
                </div>
            </div>
        </body>
        </html>
        """
        
        return html


    def profile_single_model(self, model_info: ModelInfo) -> IntegratedModelResult:
        """Profile a single model with full framework integration."""
        self.logger.info(f"Profiling model: {model_info.name}")
        
        start_time = time.time()
        profiler_results = {}
        error_messages = []
        advancement_summary = {}
        
        # Framework metadata
        discovery_metadata = {
            'discovery_method': 'unified_discovery',
            'model_validation': self.config.validate_models,
            'cache_used': self.config.enable_caching
        }
        
        loader_metadata = {
            'loader_type': 'framework_integrated',
            'error_strategy': 'graceful'
        }
        
        try:
            # Load model using the FULL framework (not just ModelLoader)
            self.logger.info(f"Loading model with GGUF Framework: {model_info.name}")
            
            # Use the framework's load_model method
            if not self.framework.load_model(model_info.path):
                raise RuntimeError(f"Failed to load model: {model_info.path}")
            
            loader_metadata['load_success'] = True
            loader_metadata['load_time'] = time.time() - start_time
            
            # Run profilers with the REAL framework (no wrapper needed!)
            for profiler_name, profiler in self.profilers.items():
                try:
                    self.logger.info(f"  Running {profiler_name} profiler...")
                    
                    # Pass the framework directly - it already has chat() method!
                    result = profiler.profile_model(self.framework)  # Clean and simple!
                    
                    if result and result.success:
                        profiler_results[profiler_name] = result
                        
                        # Check advancement eligibility
                        advancement_summary[profiler_name] = result.metrics.quality_score >= self.config.advancement_threshold
                        
                        self.logger.info(f"  ✅ {profiler_name}: {result.metrics.quality_score:.3f}")
                    else:
                        error_msg = f"Profiler {profiler_name} failed"
                        if result and hasattr(result, 'error_message'):
                            error_msg += f": {result.error_message}"
                        error_messages.append(error_msg)
                        self.logger.error(f"  ❌ {error_msg}")
                        
                except Exception as e:
                    error_msg = f"Profiler {profiler_name} failed: {e}"
                    error_messages.append(error_msg)
                    self.logger.error(f"  ❌ {error_msg}")
            
            # Calculate overall metrics
            overall_score = sum(r.metrics.quality_score for r in profiler_results.values()) / len(profiler_results) if profiler_results else 0.0
            success = len(profiler_results) > 0 and len(error_messages) < len(self.profilers)
            
        except Exception as e:
            error_msg = f"Model profiling failed: {e}"
            self.logger.error(error_msg)
            error_messages.append(error_msg)
            success = False
            overall_score = 0.0
            loader_metadata['load_success'] = False
        
        finally:
            # Unload model from framework
            try:
                # The framework should handle unloading
                if hasattr(self.framework, 'unload_model'):
                    self.framework.unload_model()
                elif hasattr(self.framework, 'model_loader') and hasattr(self.framework.model_loader, 'unload_model'):
                    self.framework.model_loader.unload_model()
            except:
                pass
        
        # Create integrated result (rest remains the same)
        duration = time.time() - start_time
        result = IntegratedModelResult(
            model_info=model_info,
            profiling_session_id=self.session_id,
            profiler_results=profiler_results,
            overall_score=overall_score,
            advancement_summary=advancement_summary,
            discovery_metadata=discovery_metadata,
            loader_metadata=loader_metadata,
            framework_version="2.0.0",
            profiling_start_time=datetime.now().isoformat(),
            profiling_duration_seconds=duration,
            success=success,
            error_messages=error_messages
        )
        
        self.logger.info(f"Completed {model_info.name} in {duration:.1f}s (Score: {overall_score:.3f})")
        return result



class ModelLoaderFrameworkWrapper:
    """
    Wrapper that provides a framework-like interface for profilers.
    
    This class wraps your existing ModelLoader to provide the chat() method
    that profilers expect, without requiring a full GGUFFramework instance.
    """
    
    def __init__(self, model_loader, model_info: ModelInfo):
        self.model_loader = model_loader
        self.current_model = model_info
        self._is_ready = False
        
    def chat(self, message: str, **kwargs) -> GGUFResponse:
        """
        Chat interface that profilers expect.
        
        Args:
            message: The prompt/message to send to the model
            **kwargs: Additional generation parameters
            
        Returns:
            GGUFResponse object with the model's response
        """
        if not self.model_loader.is_loaded:
            return GGUFResponse(
                content="",
                success=False,
                error_message="No model loaded",
                execution_time=0.0,
                model_used="none"
            )
        
        try:
            start_time = time.time()
            
            # Use the model loader's generate method
            # Adjust these parameters based on your actual ModelLoader interface
            generation_params = {
                'max_tokens': kwargs.get('max_tokens', 800),
                'temperature': kwargs.get('temperature', 0.7),
                'stop': kwargs.get('stop', None),
                **kwargs
            }
            
            # Call the model loader's generation method
            # Note: You might need to adjust this based on your actual ModelLoader interface
            if hasattr(self.model_loader, 'generate'):
                response_content = self.model_loader.generate(message, **generation_params)
            elif hasattr(self.model_loader, 'chat'):
                response_obj = self.model_loader.chat(message, **generation_params)
                if isinstance(response_obj, GGUFResponse):
                    return response_obj
                else:
                    response_content = str(response_obj)
            else:
                # Fallback: try to call the model loader directly
                response_content = str(self.model_loader(message, **generation_params))
            
            execution_time = time.time() - start_time
            
            # Create proper GGUFResponse
            return GGUFResponse(
                content=response_content if response_content else "",
                success=bool(response_content),
                error_message=None if response_content else "Empty response from model",
                execution_time=execution_time,
                model_used=self.current_model.name,
                metadata={
                    "generation_params": generation_params,
                    "wrapper": "ModelLoaderFrameworkWrapper"
                }
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"Model generation failed in wrapper: {e}")
            
            return GGUFResponse(
                content="",
                success=False,
                error_message=f"Generation failed: {str(e)}",
                execution_time=execution_time,
                model_used=self.current_model.name,
                metadata={"error": "generation_failed", "wrapper": "ModelLoaderFrameworkWrapper"}
            )
    
    def is_ready(self) -> bool:
        """Check if the wrapper is ready for chat interactions."""
        return self.model_loader.is_loaded if hasattr(self.model_loader, 'is_loaded') else True
    
    def get_status(self) -> Dict[str, Any]:
        """Get wrapper status information."""
        return {
            "ready": self.is_ready(),
            "current_model": self.current_model.name,
            "model_loaded": self.model_loader.is_loaded if hasattr(self.model_loader, 'is_loaded') else True,
            "wrapper_type": "ModelLoaderFrameworkWrapper"
        }



# Add this class to your profile_models.py - it's a simple, purpose-built solution

class SimpleFrameworkInterface:
    """
    Simple, lightweight framework interface for profiling.
    
    This provides just what profilers need (chat method) without the complexity
    of the full GGUFFramework, avoiding auto-loading and model conflicts.
    """
    
    def __init__(self):
        # Create a fresh ModelLoader for each profiling session
        from llm.gguf.model_loader import ModelLoader
        
        loader_config = {
            'error_strategy': ErrorStrategy.GRACEFUL,
            'max_tokens': 1000,
            'temperature': 0.7,
            'context_size': 4096
        }
        
        self.model_loader = ModelLoader(config=loader_config)
        self.current_model = None
        self._is_ready = False
        
    def load_model(self, model_path: str) -> bool:
        """Load a model for profiling."""
        try:
            # Ensure any previous model is unloaded
            if hasattr(self.model_loader, 'is_loaded') and self.model_loader.is_loaded:
                self.model_loader.unload_model()
            
            # Load the new model
            success = self.model_loader.load_model(model_path)
            self._is_ready = success
            
            if success:
                # Create model info object
                from pathlib import Path
                model_file = Path(model_path)
                self.current_model = type('ModelInfo', (), {
                    'name': model_file.name,
                    'path': model_path,
                    'size_mb': model_file.stat().st_size / (1024 * 1024) if model_file.exists() else 0,
                    'model_id': model_file.stem
                })()
            
            return success
            
        except Exception as e:
            logging.getLogger(__name__).error(f"Failed to load model {model_path}: {e}")
            self._is_ready = False
            return False
    
    def chat(self, message: str, **kwargs) -> GGUFResponse:
        """
        Chat interface that profilers expect.
        Simple wrapper around ModelLoader.generate()
        """
        if not self._is_ready or not hasattr(self.model_loader, 'is_loaded') or not self.model_loader.is_loaded:
            return GGUFResponse(
                content="",
                success=False,
                error_message="No model loaded",
                execution_time=0.0,
                model_used="none"
            )
        
        try:
            start_time = time.time()
            
            # Prepare generation parameters
            generation_params = {
                'max_tokens': kwargs.get('max_tokens', 800),
                'temperature': kwargs.get('temperature', 0.7),
                'stop': kwargs.get('stop', None),
            }
            
            # Call the model loader's generate method
            if hasattr(self.model_loader, 'generate'):
                response_content = self.model_loader.generate(message, **generation_params)
            else:
                response_content = "Mock response for testing"
            
            execution_time = time.time() - start_time
            
            # Create proper GGUFResponse
            return GGUFResponse(
                content=response_content if response_content else "",
                success=bool(response_content),
                error_message=None if response_content else "Empty response from model",
                execution_time=execution_time,
                model_used=self.current_model.name if self.current_model else "unknown",
                metadata={
                    "generation_params": generation_params,
                    "interface": "SimpleFrameworkInterface"
                }
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            logging.getLogger(__name__).error(f"Generation failed: {e}")
            
            return GGUFResponse(
                content="",
                success=False,
                error_message=f"Generation failed: {str(e)}",
                execution_time=execution_time,
                model_used=self.current_model.name if self.current_model else "unknown",
                metadata={"error": "generation_failed", "interface": "SimpleFrameworkInterface"}
            )
    
    def unload_model(self):
        """Unload the current model."""
        try:
            if hasattr(self.model_loader, 'unload_model'):
                self.model_loader.unload_model()
            self._is_ready = False
            self.current_model = None
        except Exception as e:
            logging.getLogger(__name__).warning(f"Failed to unload model: {e}")
    
    def is_ready(self) -> bool:
        """Check if ready for chat."""
        return self._is_ready
    
    def get_status(self) -> Dict[str, Any]:
        """Get status information."""
        return {
            "ready": self.is_ready(),
            "current_model": self.current_model.name if self.current_model else None,
            "model_loaded": hasattr(self.model_loader, 'is_loaded') and self.model_loader.is_loaded,
            "interface_type": "SimpleFrameworkInterface"
        }


def _initialize_real_components(self):
    """Initialize real framework components with simple interface."""
    self.logger.info("Using simple framework interface (no auto-loading)")
    
    # Use the simple interface instead of the full framework
    self.framework = SimpleFrameworkInterface()
    self.logger.info("✅ Simple Framework Interface initialized")
    
    # Initialize unified discovery
    discovery_config_dict = self.config.discovery_config or {}
    if self.config.models_dir:
        discovery_config_dict['model_search_paths'] = [self.config.models_dir]
    
    discovery_config_dict.update({
        'max_models': self.config.max_models,
        'enable_caching': self.config.enable_caching,
        'validate_models': self.config.validate_models
    })
    
    self.discovery = create_unified_discovery(discovery_config_dict)
    self.logger.info(f"✅ Unified discovery initialized with caching: {self.config.enable_caching}")
    
    # Initialize profilers
    self._initialize_profilers()
    
    # Initialize profile storage
    try:
        storage_dir = self.output_dir / "profiles"
        storage_dir.mkdir(exist_ok=True)
        self.profile_storage = ProfileStorage(str(storage_dir))
        self.logger.info("✅ Profile storage initialized")
    except Exception as e:
        self.logger.warning(f"Profile storage initialization failed: {e}")


# And simplify your profile_single_model method:

def profile_single_model(self, model_info: ModelInfo) -> IntegratedModelResult:
    """Profile a single model with simple framework interface."""
    self.logger.info(f"Profiling model: {model_info.name}")
    
    start_time = time.time()
    profiler_results = {}
    error_messages = []
    advancement_summary = {}
    
    # Framework metadata
    discovery_metadata = {
        'discovery_method': 'unified_discovery',
        'model_validation': self.config.validate_models,
        'cache_used': self.config.enable_caching
    }
    
    loader_metadata = {
        'loader_type': 'simple_interface',
        'error_strategy': 'graceful'
    }
    
    try:
        # Load model with simple interface
        self.logger.info(f"Loading model with Simple Framework Interface: {model_info.name}")
        
        if not self.framework.load_model(model_info.path):
            raise RuntimeError(f"Failed to load model: {model_info.path}")
        
        loader_metadata['load_success'] = True
        loader_metadata['load_time'] = time.time() - start_time
        
        # Verify framework is ready
        if not self.framework.is_ready():
            raise RuntimeError("Framework interface not ready after model load")
        
        # Run profilers
        for profiler_name, profiler in self.profilers.items():
            try:
                self.logger.info(f"  Running {profiler_name} profiler...")
                
                # Pass the simple framework interface
                result = profiler.profile_model(self.framework)
                
                if result and result.success:
                    profiler_results[profiler_name] = result
                    
                    # Check advancement eligibility
                    advancement_summary[profiler_name] = result.metrics.quality_score >= self.config.advancement_threshold
                    
                    self.logger.info(f"  ✅ {profiler_name}: {result.metrics.quality_score:.3f}")
                else:
                    error_msg = f"Profiler {profiler_name} failed"
                    if result and hasattr(result, 'error_message'):
                        error_msg += f": {result.error_message}"
                    error_messages.append(error_msg)
                    self.logger.error(f"  ❌ {error_msg}")
                    
            except Exception as e:
                error_msg = f"Profiler {profiler_name} failed: {e}"
                error_messages.append(error_msg)
                self.logger.error(f"  ❌ {error_msg}")
        
        # Calculate overall metrics
        overall_score = sum(r.metrics.quality_score for r in profiler_results.values()) / len(profiler_results) if profiler_results else 0.0
        success = len(profiler_results) > 0 and len(error_messages) < len(self.profilers)
        
    except Exception as e:
        error_msg = f"Model profiling failed: {e}"
        self.logger.error(error_msg)
        error_messages.append(error_msg)
        success = False
        overall_score = 0.0
        loader_metadata['load_success'] = False
    
    finally:
        # Always unload the model
        try:
            self.framework.unload_model()
            self.logger.debug("Model unloaded successfully")
        except Exception as e:
            self.logger.warning(f"Failed to unload model: {e}")
    
    # Create integrated result
    duration = time.time() - start_time
    result = IntegratedModelResult(
        model_info=model_info,
        profiling_session_id=self.session_id,
        profiler_results=profiler_results,
        overall_score=overall_score,
        advancement_summary=advancement_summary,
        discovery_metadata=discovery_metadata,
        loader_metadata=loader_metadata,
        framework_version="2.0.0",
        profiling_start_time=datetime.now().isoformat(),
        profiling_duration_seconds=duration,
        success=success,
        error_messages=error_messages
    )
    
    self.logger.info(f"Completed {model_info.name} in {duration:.1f}s (Score: {overall_score:.3f})")
    return result

def test_single_model_debug():
    """Test a single model with debug logging."""
    from llm.gguf.model_loader import ModelLoader
    from llm.gguf.model_profiling.profilers.basic.sentiment_basic_profiler import SentimentBasicProfiler
    
    # Initialize model loader
    model_loader = ModelLoader()
    
    # Use a model that we know loads successfully
    test_model_path = "C:/Users/Windows/.cache/lm-studio/models/mradermacher/unsloth.Q4_K_M.gguf"  # Adjust path
    
    if not model_loader.load_model(test_model_path):
        print("❌ Failed to load test model")
        return
        
    print("✅ Test model loaded")
    
    # Create wrapper
    model_info = ModelInfo(name="test", path=test_model_path, size_mb=100, model_id="test")
    wrapper = ModelLoaderFrameworkWrapper(model_loader, model_info)
    
    # Test direct chat
    print("\n🧪 Testing direct chat...")
    response = wrapper.chat("What is 2+2? Please answer briefly.")
    print(f"Response: {response.content}")
    print(f"Success: {response.success}")
    
    # Test with profiler
    print("\n🧪 Testing with profiler...")
    profiler = SentimentBasicProfiler()
    result = profiler.profile_model(wrapper)
    print(f"Profiler success: {result.success}")
    print(f"Profiler score: {result.metrics.quality_score}")
    
    model_loader.unload_model()






def parse_arguments():
    """Parse command line arguments for integrated profiler."""
    parser = argparse.ArgumentParser(
        description="Integrated GGUF Model Profiler with Full Framework Support",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Framework Integration Features:
  • Unified Discovery System for intelligent model finding
  • Framework Model Loader with robust error handling  
  • Tiered Profiling with automatic expert advancement
  • Profile Storage with caching and persistence
  • Comprehensive reporting with framework metadata

Examples:
  # Use framework discovery with default paths
  python integrated_gguf_profiler.py --auto-discover

  # Profile specific directory with framework integration
  python integrated_gguf_profiler.py --models-dir /path/to/models --use-caching

  # Advanced profiling with parallel processing
  python integrated_gguf_profiler.py --models-dir /path/to/models --mode comprehensive --parallel 3

  # Profile single model with detailed analysis
  python integrated_gguf_profiler.py --single-model /path/to/model.gguf --verbose

  # Use configuration file for complex setups
  python integrated_gguf_profiler.py --config integrated_config.json
        """
    )
    
    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--models-dir", "-d",
        help="Directory for model discovery using unified discovery system"
    )
    input_group.add_argument(
        "--single-model", "-m",
        help="Single model path for focused profiling"
    )
    input_group.add_argument(
        "--auto-discover", "-a",
        action="store_true",
        help="Use framework default discovery paths"
    )
    input_group.add_argument(
        "--config", "-c",
        help="JSON configuration file for advanced setups"
    )
    
    # Framework integration options
    framework_group = parser.add_argument_group("Framework Integration")
    framework_group.add_argument(
        "--use-caching",
        action="store_true",
        default=True,
        help="Enable unified discovery caching (default: enabled)"
    )
    framework_group.add_argument(
        "--no-caching",
        action="store_true",
        help="Disable discovery caching"
    )
    framework_group.add_argument(
        "--validate-models",
        action="store_true",
        default=True,
        help="Enable model validation during discovery (default: enabled)"
    )
    framework_group.add_argument(
        "--advancement-threshold",
        type=float,
        default=0.7,
        help="Score threshold for expert profiler advancement (default: 0.7)"
    )
    
    # Profiling options
    profiling_group = parser.add_argument_group("Profiling Options")
    profiling_group.add_argument(
        "--mode",
        choices=["quick", "full", "comprehensive"],
        default="full",
        help="Profiling mode (default: full)"
    )
    profiling_group.add_argument(
        "--profilers",
        nargs="+",
        help="Specific profilers to use (default: all available)"
    )
    profiling_group.add_argument(
        "--max-models",
        type=int,
        help="Maximum number of models to profile"
    )
    profiling_group.add_argument(
        "--parallel", "-p",
        type=int,
        default=1,
        help="Parallel model processing (default: 1)"
    )
    profiling_group.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Timeout per model in seconds (default: 300)"
    )
    
    # Output options
    output_group = parser.add_argument_group("Output Options")
    output_group.add_argument(
        "--output", "-o",
        default="./integrated_profiling_results",
        help="Output directory (default: ./integrated_profiling_results)"
    )
    output_group.add_argument(
        "--formats",
        nargs="+",
        choices=["json", "html", "csv"],
        default=["json", "html"],
        help="Export formats (default: json html)"
    )
    output_group.add_argument(
        "--include-metadata",
        action="store_true",
        default=True,
        help="Include framework metadata in reports (default: enabled)"
    )
    
    # Logging options
    logging_group = parser.add_argument_group("Logging Options")
    logging_group.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    logging_group.add_argument(
        "--log-file",
        help="Log file path"
    )
    
    return parser.parse_args()


def load_integrated_config(config_path: str) -> IntegratedProfilingConfig:
    """Load integrated configuration from JSON file."""
    try:
        with open(config_path, 'r') as f:
            config_data = json.load(f)
        
        return IntegratedProfilingConfig(**config_data)
    except Exception as e:
        print(f"Error loading config file {config_path}: {e}")
        sys.exit(1)


def main():
    """Main entry point for integrated GGUF profiler."""
    args = parse_arguments()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    setup_logging(level=log_level, log_file=args.log_file)
    logger = logging.getLogger(__name__)
    
    print("🚀 Integrated GGUF Model Profiler Starting...")
    print("=" * 70)
    
    # Load configuration
    if args.config:
        config = load_integrated_config(args.config)
    else:
        # Handle caching options
        use_caching = args.use_caching and not args.no_caching
        
        config = IntegratedProfilingConfig(
            models_dir=args.models_dir if not args.auto_discover else None,
            single_model=args.single_model,
            profiling_mode=args.mode,
            enabled_profilers=args.profilers,
            advancement_threshold=args.advancement_threshold,
            parallel_models=args.parallel,
            timeout_per_model=args.timeout,
            max_models=args.max_models,
            output_dir=args.output,
            export_formats=args.formats,
            include_framework_metadata=args.include_metadata,
            use_framework_discovery=True,
            use_framework_loader=True,
            enable_caching=use_caching,
            validate_models=args.validate_models
        )
    
    # Print configuration summary
    print(f"🔧 Framework Integration: {'✅ Full' if FRAMEWORK_AVAILABLE else '⚠️ Mock Mode'}")
    print(f"📁 Discovery Method: {'Auto-Discovery' if args.auto_discover else 'Custom Path'}")
    print(f"🎯 Profiling Mode: {config.profiling_mode}")
    print(f"📊 Output Directory: {config.output_dir}")
    print(f"🔄 Parallel Processing: {config.parallel_models} models")
    print(f"💾 Caching Enabled: {config.enable_caching}")
    print(f"✅ Model Validation: {config.validate_models}")
    print(f"📈 Advancement Threshold: {config.advancement_threshold}")
    print(f"📝 Export Formats: {', '.join(config.export_formats)}")
    print()
    
    try:
        # Initialize integrated profiler
        profiler = IntegratedGGUFProfiler(config)
        
        # Profile models with framework integration
        logger.info("Starting integrated model profiling...")
        results = profiler.profile_all_models()
        
        if not results:
            print("❌ No models were successfully profiled")
            return 1
        
        # Generate and export integrated report
        logger.info("Generating integrated comprehensive report...")
        report = profiler.generate_integrated_report(results)
        profiler.export_results(report)
        
        # Print summary with framework integration details
        print("\n" + "=" * 70)
        print("✅ INTEGRATED PROFILING COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        
        overall_stats = report.get('overall_statistics', {})
        framework_metadata = report.get('framework_metadata', {})
        
        print(f"📊 Models profiled: {overall_stats.get('successful_models', 0)}/{overall_stats.get('total_models', 0)}")
        print(f"⏱️  Total time: {overall_stats.get('total_profiling_time', 0):.1f} seconds")
        print(f"🎯 Average score: {overall_stats.get('average_score', 0):.3f}")
        print(f"🔧 Integration quality: {framework_metadata.get('integration_quality', 'unknown').upper()}")
        
        # Show advancement summary
        advancement_analysis = report.get('advancement_analysis', {})
        if advancement_analysis:
            print(f"\n🚀 EXPERT ADVANCEMENT SUMMARY:")
            for profiler, analysis in advancement_analysis.items():
                rate = analysis.get('advancement_rate', 0)
                eligible = analysis.get('eligible_for_expert', 0)
                print(f"  • {profiler.replace('_', ' ').title()}: {eligible} models ({rate:.1%} rate)")
        
        # Show top models
        model_rankings = report.get('model_rankings', [])
        if model_rankings:
            print(f"\n🏆 TOP 3 MODELS:")
            for i, model in enumerate(model_rankings[:3], 1):
                advancement_count = sum(1 for advanced in model.get('advancement_summary', {}).values() if advanced)
                print(f"  {i}. {model['model_name']} - Score: {model['overall_score']:.3f} ({advancement_count} expert advancements)")
        
        print(f"\n📁 Integrated results exported to: {config.output_dir}")
        print(f"🌐 View HTML report: {Path(config.output_dir) / f'{profiler.session_id}_integrated_report.html'}")
        print(f"📊 Framework metadata included in all exports")
        
        return 0
        
    except KeyboardInterrupt:
        print("\n⏹️  Integrated profiling interrupted by user")
        return 1
    except Exception as e:
        logger.error(f"Integrated profiling failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())