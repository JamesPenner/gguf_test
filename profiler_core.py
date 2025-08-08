"""
profiler_core.py - GGUF Framework Profiler Core System

Part of the GGUF Framework project.
Orchestrates the profiling system, manages profiler discovery, execution, and results.

Key Features:
- Automatic profiler discovery and registration
- Coordinated execution of multiple profilers
- Result aggregation and storage
- Integration with existing framework components
- Clean error handling and recovery

Author: GGUF Framework Project
Version: 2.0.0 (INTEGRATED)

FIXES APPLIED:
- Fixed interface compatibility with working profilers
- Removed complex auto-discovery in favor of explicit registration
- Fixed profiler.profile_model(framework) call signature
- Integrated properly with profile_storage.py
- Added proper error handling and validation
"""

import sys
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass
from datetime import datetime

# Add project paths
sys.path.insert(0, "O:/SPPE/Analytics/Scripts")
import setup_paths

# Project imports
from llm.gguf.gguf_types import ProfilerResult, BaseTaskMetrics
from llm.gguf.exceptions import GGUFError, GGUFProfilerError, handle_error, ErrorStrategy

# Import base profiler components
try:
    from llm.gguf.model_profiling.base_profiler import (
        BaseProfiler, ProfilingMode, ProfilerTier, ProfilerTestCase, 
        ProfilerTestResult
    )
    BASE_PROFILER_AVAILABLE = True
except ImportError:
    BASE_PROFILER_AVAILABLE = False

# Import storage system
try:
    from llm.gguf.model_profiling.profile_storage import ProfileStorage
    STORAGE_AVAILABLE = True
except ImportError:
    STORAGE_AVAILABLE = False

logger = logging.getLogger(__name__)


def normalize_profiling_mode(mode: Union[str, ProfilingMode]) -> ProfilingMode:
    """Convert string mode to ProfilingMode enum."""
    if isinstance(mode, str):
        mode_map = {
            'quick': ProfilingMode.QUICK,
            'full': ProfilingMode.FULL,
            'comprehensive': ProfilingMode.COMPREHENSIVE
        }
        return mode_map.get(mode.lower(), ProfilingMode.FULL)
    return mode


@dataclass
class ProfilerExecutionResult:
    """Result of executing a single profiler."""
    profiler_name: str
    success: bool
    result: Optional[ProfilerResult]
    execution_time_ms: float
    error_message: Optional[str] = None
    

class ProfilerCore:
    """
    Core profiling system that orchestrates profiler discovery, execution, and storage.
    
    This is the main coordination class that:
    1. Manages profiler registration (explicit, not auto-discovery)
    2. Executes profilers against models
    3. Aggregates and stores results
    4. Provides clean API for the rest of the framework
    """
    
    def __init__(self, profiles_dir: Optional[str] = None):
        """
        Initialize the profiler core system.
        
        Args:
            profiles_dir: Directory for storing profiles (optional)
        """
        self.logger = logging.getLogger(__name__)
        
        if not BASE_PROFILER_AVAILABLE:
            raise GGUFProfilerError("BaseProfiler not available - cannot initialize ProfilerCore")
        
        # Initialize storage
        if STORAGE_AVAILABLE:
            self.storage = ProfileStorage(profiles_dir)
        else:
            self.logger.warning("ProfileStorage not available - results will not be persisted")
            self.storage = None
        
        # Profiler registry - explicitly registered profilers
        self.profilers: Dict[str, BaseProfiler] = {}
        
        # Load and register available profilers
        self._register_available_profilers()
        
        self.logger.info(f"ProfilerCore initialized with {len(self.profilers)} profilers")
    
    def _register_available_profilers(self):
        """Register the known working profilers explicitly."""
        # Import and register your working profilers
        try:
            # Sentiment Basic Profiler
            from llm.gguf.model_profiling.profilers.basic.sentiment_basic_profiler import SentimentBasicProfiler
            self.register_profiler(SentimentBasicProfiler())
            self.logger.info("Registered SentimentBasicProfiler")
        except ImportError as e:
            self.logger.warning(f"Could not import SentimentBasicProfiler: {e}")
        
        try:
            # JSON Basic Profiler
            from llm.gguf.model_profiling.profilers.basic.json_basic_profiler import JSONBasicProfiler
            self.register_profiler(JSONBasicProfiler())
            self.logger.info("Registered JSONBasicProfiler")
        except ImportError as e:
            self.logger.warning(f"Could not import JSONBasicProfiler: {e}")
        
        try:
            # Code Basic Profiler (if it exists)
            from llm.gguf.model_profiling.profilers.basic.code_basic_profiler import CodeBasicProfiler
            self.register_profiler(CodeBasicProfiler())
            self.logger.info("Registered CodeBasicProfiler")
        except ImportError as e:
            self.logger.warning(f"Could not import CodeBasicProfiler: {e}")
        
        # Try alternative import paths for profilers
        try:
            from llm.gguf.model_profiling.profilers.sentiment_basic_profiler import SentimentBasicProfiler
            if "sentiment_basic" not in self.profilers:
                self.register_profiler(SentimentBasicProfiler())
                self.logger.info("Registered SentimentBasicProfiler (alternative path)")
        except ImportError:
            pass
        
        try:
            from llm.gguf.model_profiling.profilers.json_basic_profiler import JSONBasicProfiler
            if "json_basic" not in self.profilers:
                self.register_profiler(JSONBasicProfiler())
                self.logger.info("Registered JSONBasicProfiler (alternative path)")
        except ImportError:
            pass
    
    def _check_profiler_supports_mode(self, profiler: BaseProfiler, mode: ProfilingMode) -> bool:
        """
        Check if a profiler supports a given mode, handling different interface patterns.
        
        Args:
            profiler: Profiler instance to check
            mode: Profiling mode to check support for
            
        Returns:
            bool: True if the profiler supports the mode
        """
        try:
            # First try the standard method
            if hasattr(profiler, 'supports_mode') and callable(profiler.supports_mode):
                return profiler.supports_mode(mode)
            
            # Fallback: check supported_modes property directly
            elif hasattr(profiler, 'supported_modes'):
                supported_modes = profiler.supported_modes
                if isinstance(supported_modes, list):
                    return mode in supported_modes
                else:
                    # supported_modes might be a property returning a list
                    try:
                        return mode in list(supported_modes)
                    except (TypeError, AttributeError):
                        pass
            
            # Final fallback: assume all basic profilers support standard modes
            # Most basic profilers should support QUICK and FULL modes
            standard_modes = [ProfilingMode.QUICK, ProfilingMode.FULL]
            if hasattr(profiler, 'profiler_tier'):
                if profiler.profiler_tier == ProfilerTier.BASIC:
                    return mode in standard_modes
            
            # Default: assume it supports the mode (let the profiler handle unsupported modes)
            self.logger.warning(f"Cannot determine mode support for {profiler.profiler_name}, assuming supported")
            return True
            
        except Exception as e:
            self.logger.warning(f"Error checking mode support for {profiler.profiler_name}: {e}")
            return True  # Default to allowing execution

    
    

    def register_profiler(self, profiler: BaseProfiler) -> bool:
        """
        Register a profiler with the core system.
        
        Args:
            profiler: Profiler instance to register
            
        Returns:
            bool: True if registration was successful
            
        Raises:
            GGUFProfilerError: If profiler is not a BaseProfiler instance
        """
        if not isinstance(profiler, BaseProfiler):
            raise GGUFProfilerError(f"Profiler must inherit from BaseProfiler, got {type(profiler)}")
        
        profiler_name = profiler.profiler_name
        if profiler_name in self.profilers:
            self.logger.warning(f"Profiler '{profiler_name}' already registered, replacing")
        
        self.profilers[profiler_name] = profiler
        self.logger.debug(f"Registered profiler: {profiler_name}")
        
        # Return True to indicate successful registration
        return True
    
    def get_available_profilers(self) -> List[str]:
        """Get list of available profiler names."""
        return list(self.profilers.keys())
    
    def get_profiler_info(self, profiler_name: str) -> Optional[Dict[str, Any]]:
        """Get information about a specific profiler."""
        if profiler_name not in self.profilers:
            return None
        
        profiler = self.profilers[profiler_name]
        return profiler.get_profiler_info()

    def profile_model(self, 
                    framework,
                    profilers: Optional[List[str]] = None,
                    mode: Union[str, ProfilingMode] = ProfilingMode.FULL,
                    force_rerun: bool = False) -> Dict[str, Any]:
        """
        Profile a model using specified profilers.
        
        Args:
            framework: GGUF framework instance
            profilers: List of profiler names to run (None = all)
            mode: Profiling mode (quick/full/comprehensive)
            force_rerun: Whether to ignore cached results
            
        Returns:
            Dictionary mapping profiler names to results
        """
        # Normalize mode
        profiling_mode = normalize_profiling_mode(mode)
        
        # Validate framework
        if not hasattr(framework, 'chat'):
            raise GGUFProfilerError("Framework must have a 'chat' method")
        
        # Determine which profilers to run
        if profilers is None:
            profilers_to_run = list(self.profilers.keys())
        else:
            # Validate requested profilers
            invalid_profilers = [p for p in profilers if p not in self.profilers]
            if invalid_profilers:
                raise GGUFProfilerError(f"Unknown profilers: {invalid_profilers}")
            profilers_to_run = profilers
        
        if not profilers_to_run:
            self.logger.warning("No profilers available to run")
            return {}
        
        self.logger.info(f"Starting profiling with {len(profilers_to_run)} profilers in {profiling_mode.value} mode")
        
        # Execute profilers
        results = {}
        execution_results = []
        
        for profiler_name in profilers_to_run:
            profiler = self.profilers[profiler_name]
            
            # Check if profiler supports the requested mode (FIXED)
            if not self._check_profiler_supports_mode(profiler, profiling_mode):
                self.logger.warning(f"Profiler '{profiler_name}' does not support {profiling_mode.value} mode, skipping")
                continue
            
            # Execute profiler
            exec_result = self._execute_profiler(framework, profiler, profiling_mode)
            execution_results.append(exec_result)
            
            if exec_result.success and exec_result.result:
                results[profiler_name] = exec_result.result
                
                # Store result if storage available
                if self.storage:
                    model_id = self._get_model_id(framework)
                    self.storage.store_profile(model_id, profiler_name, exec_result.result)
            else:
                self.logger.warning(f"Profiler '{profiler_name}' failed: {exec_result.error_message}")
        
        # Log summary
        successful = len([r for r in execution_results if r.success])
        total_time = sum(r.execution_time_ms for r in execution_results)
        
        self.logger.info(f"Profiling completed: {successful}/{len(execution_results)} successful, "
                        f"total time: {total_time:.1f}ms")
        
        return results

    
    def _execute_profiler(self, framework, profiler: BaseProfiler, mode: ProfilingMode) -> ProfilerExecutionResult:
        """Execute a single profiler and return results."""
        start_time = time.time()
        profiler_name = profiler.profiler_name
        
        try:
            self.logger.debug(f"Executing profiler: {profiler_name}")
            
            # FIXED: Call profiler with just framework (no mode parameter)
            # Your working profilers only accept framework as parameter
            result = profiler.profile_model(framework)
            
            execution_time = (time.time() - start_time) * 1000  # Convert to ms
            
            if result is None:
                return ProfilerExecutionResult(
                    profiler_name=profiler_name,
                    success=False,
                    result=None,
                    execution_time_ms=execution_time,
                    error_message="Profiler returned None result"
                )
            
            return ProfilerExecutionResult(
                profiler_name=profiler_name,
                success=True,
                result=result,
                execution_time_ms=execution_time
            )
            
        except Exception as e:
            execution_time = (time.time() - start_time) * 1000
            error_msg = f"Profiler execution failed: {str(e)}"
            self.logger.error(f"Error in profiler '{profiler_name}': {error_msg}")
            
            return ProfilerExecutionResult(
                profiler_name=profiler_name,
                success=False,
                result=None,
                execution_time_ms=execution_time,
                error_message=error_msg
            )
    
    def _get_model_id(self, framework) -> str:
        """Extract model ID from framework for storage purposes."""
        # Try different ways to get model ID
        if hasattr(framework, 'current_model') and framework.current_model:
            if hasattr(framework.current_model, 'model_path'):
                return Path(framework.current_model.model_path).stem
            elif hasattr(framework.current_model, 'name'):
                return framework.current_model.name
        
        if hasattr(framework, 'model_path') and framework.model_path:
            return Path(framework.model_path).stem
        
        # Fallback
        return f"model_{int(time.time())}"
    
    def get_system_info(self) -> Dict[str, Any]:
        """Get comprehensive system information."""
        profiler_info = {}
        for name, profiler in self.profilers.items():
            profiler_info[name] = profiler.get_profiler_info()
        
        return {
            'total_profilers': len(self.profilers),
            'available_profilers': list(self.profilers.keys()),
            'profiler_details': profiler_info,
            'storage_available': self.storage is not None,
            'storage_stats': self.storage.get_storage_stats() if self.storage else {},
            'base_profiler_available': BASE_PROFILER_AVAILABLE,
            'core_version': '2.0.0'
        }
    
    def validate_system(self) -> Dict[str, Any]:
        """Validate the profiling system integrity."""
        validation = {
            'system_healthy': True,
            'issues': [],
            'profiler_validations': {},
            'total_profilers': len(self.profilers)
        }
        
        # Validate each profiler
        for name, profiler in self.profilers.items():
            try:
                # Basic validation
                info = profiler.get_profiler_info()
                
                # Check if profiler can generate test cases
                test_cases = profiler.get_test_cases(ProfilingMode.QUICK)
                if not test_cases:
                    validation['issues'].append(f"Profiler '{name}' returns no test cases")
                    validation['system_healthy'] = False
                
                validation['profiler_validations'][name] = {
                    'valid': True,
                    'test_cases_count': len(test_cases),
                    'info': info
                }
                
            except Exception as e:
                validation['issues'].append(f"Profiler '{name}' validation failed: {str(e)}")
                validation['profiler_validations'][name] = {
                    'valid': False,
                    'error': str(e)
                }
                validation['system_healthy'] = False
        
        # Validate storage
        if not self.storage:
            validation['issues'].append("Profile storage not available")
        
        # Overall health check
        if len(self.profilers) == 0:
            validation['issues'].append("No profilers registered")
            validation['system_healthy'] = False
        
        return validation
    
    def export_report(self, model_id: Optional[str] = None, output_path: Optional[str] = None) -> str:
        """
        Export a profiling report.
        
        Args:
            model_id: Specific model to report on (None = all models)
            output_path: Where to save report (None = return as string)
            
        Returns:
            Report content as string
        """
        if not self.storage:
            return "Profile storage not available - cannot generate report"
        
        report_lines = []
        report_lines.append("GGUF Framework Model Profiling Report")
        report_lines.append("=" * 50)
        report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        
        # System overview
        system_info = self.get_system_info()
        report_lines.append("System Overview:")
        report_lines.append(f"  Total Profilers: {system_info['total_profilers']}")
        report_lines.append(f"  Available Profilers: {', '.join(system_info['available_profilers'])}")
        report_lines.append("")
        
        # Model profiles
        if model_id:
            models_to_report = [model_id] if model_id in self.storage.list_models() else []
        else:
            models_to_report = self.storage.list_models()
        
        for model in models_to_report:
            report_lines.append(f"Model: {model}")
            report_lines.append("-" * 30)
            
            profiles = self.storage.get_model_profiles(model)
            if not profiles:
                report_lines.append("  No profiles available")
            else:
                for profiler_name, profile_data in profiles.items():
                    report_lines.append(f"  {profiler_name}:")
                    if isinstance(profile_data, dict):
                        if 'quality_score' in profile_data:
                            report_lines.append(f"    Quality Score: {profile_data['quality_score']:.3f}")
                        if 'success_rate' in profile_data:
                            report_lines.append(f"    Success Rate: {profile_data['success_rate']:.1%}")
                        if 'execution_time_ms' in profile_data:
                            report_lines.append(f"    Execution Time: {profile_data['execution_time_ms']:.1f}ms")
                    report_lines.append("")
            
            report_lines.append("")
        
        report_content = "\n".join(report_lines)
        
        # Save to file if requested
        if output_path:
            try:
                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write(report_content)
                self.logger.info(f"Report saved to: {output_path}")
            except Exception as e:
                self.logger.error(f"Failed to save report: {e}")
        
        return report_content


# Convenience functions for backward compatibility
def create_profiler_core(profiles_dir: Optional[str] = None) -> ProfilerCore:
    """Create a ProfilerCore instance."""
    return ProfilerCore(profiles_dir)


def validate_profiling_system(profiles_dir: Optional[str] = None) -> Dict[str, Any]:
    """Validate the profiling system without needing a framework instance."""
    try:
        core = ProfilerCore(profiles_dir)
        return core.validate_system()
    except Exception as e:
        return {
            'system_healthy': False,
            'issues': [f"System initialization failed: {str(e)}"],
            'profiler_validations': {},
            'total_profilers': 0
        }


# Module exports
__all__ = [
    'ProfilerCore',
    'ProfilerExecutionResult', 
    'normalize_profiling_mode',
    'create_profiler_core',
    'validate_profiling_system'
]


# Testing function
def test_profiler_core():
    """Test basic ProfilerCore functionality."""
    print("🔧 Testing ProfilerCore...")
    
    try:
        # Create core
        core = ProfilerCore()
        print(f"✅ ProfilerCore created with {len(core.profilers)} profilers")
        
        # Test system info
        info = core.get_system_info()
        print(f"✅ System info: {info['total_profilers']} profilers available")
        
        # Test validation
        validation = core.validate_system()
        if validation['system_healthy']:
            print("✅ System validation passed")
        else:
            print(f"⚠️  System validation issues: {validation['issues']}")
        
        print("✅ ProfilerCore tests completed!")
        
    except Exception as e:
        print(f"❌ ProfilerCore test failed: {e}")


if __name__ == "__main__":
    test_profiler_core()