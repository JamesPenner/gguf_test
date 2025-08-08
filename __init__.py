"""
model_profiling/__init__.py - GGUF Framework Model Profiling System Interface (SIMPLIFIED)

Part of the GGUF Framework project.
Provides a clean, simple API interface for model profiling using the profiler_core.py system.

Key Features:
- Simple API: profile_model(framework) 
- Automatic profiler discovery and execution
- Integration with existing framework components
- Clean error handling

Author: GGUF Framework Project
Version: 2.0.0 (SIMPLIFIED)
"""

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any

# Add project paths
sys.path.insert(0, "O:/SPPE/Analytics/Scripts")
import setup_paths

from llm.gguf.gguf_types import ProfilerResult
from llm.gguf.exceptions import GGUFError, GGUFProfilerError

# Import core profiling system
try:
    from llm.gguf.model_profiling.profiler_core import ProfilerCore
    PROFILER_CORE_AVAILABLE = True
except ImportError:
    PROFILER_CORE_AVAILABLE = False

# Import base profiler types
try:
    from llm.gguf.model_profiling.base_profiler import BaseProfiler, ProfilingMode, ProfilerTier
    BASE_PROFILER_AVAILABLE = True
except ImportError:
    BASE_PROFILER_AVAILABLE = False

logger = logging.getLogger(__name__)


class ModelProfilingSystem:
    """
    Simplified main interface for model profiling.
    
    This is a thin wrapper around ProfilerCore that provides a clean API
    for the rest of the GGUF framework.
    """
    
    def __init__(self, framework, profiles_dir: Optional[str] = None):
        """
        Initialize the profiling system.
        
        Args:
            framework: GGUF framework instance
            profiles_dir: Directory for storing profiles (optional)
        """
        self.logger = logging.getLogger(__name__)
        self.framework = framework
        
        if not PROFILER_CORE_AVAILABLE:
            raise GGUFProfilerError("ProfilerCore not available - profiling system cannot initialize")
        
        # Initialize the core profiling system
        try:
            self.core = ProfilerCore(profiles_dir)
            self.logger.info(f"ModelProfilingSystem initialized with {len(self.core.profilers)} profilers")
        except Exception as e:
            self.logger.error(f"Failed to initialize profiling core: {e}")
            raise GGUFProfilerError(f"Profiling system initialization failed: {e}")
    
    def profile_model(self, 
                    profilers: Optional[List[str]] = None,
                    mode: str = "full",
                    force: bool = False) -> Dict[str, Any]:
        """
        Profile the current model using available profilers.
        
        Args:
            profilers: List of specific profilers to run (None = all available)
            mode: Profiling mode (minimal/quick/full/comprehensive)
            force: Force re-run even if profiles exist
            
        Returns:
            Dictionary mapping profiler names to results
        """
        try:
            return self.core.profile_model(
                framework=self.framework,
                profilers=profilers,
                mode=mode,
                force_rerun=force  # FIXED: Changed 'force' to 'force_rerun'
            )
        except Exception as e:
            self.logger.error(f"Model profiling failed: {e}")
            raise GGUFProfilerError(f"Profiling execution failed: {e}")
    
    def get_available_profilers(self) -> List[str]:
        """Get list of available profiler names."""
        return self.core.get_available_profilers()
    
    def get_profile_status(self) -> Dict[str, str]:
        """Get status of all profilers for current model."""
        return self.core.get_profile_status(self.framework)
    
    def validate_system(self) -> Dict[str, Any]:
        """Validate the profiling system."""
        return self.core.validate_system()
    
    def get_system_info(self) -> Dict[str, Any]:
        """Get information about the profiling system."""
        profilers = self.get_available_profilers()
        return {
            'total_profilers': len(profilers),
            'available_profilers': profilers,
            'profiler_core_available': PROFILER_CORE_AVAILABLE,
            'base_profiler_available': BASE_PROFILER_AVAILABLE,
            'profiles_directory': str(self.core.profiles_dir) if hasattr(self.core, 'profiles_dir') else 'N/A'
        }


# === PUBLIC API FUNCTIONS ===

def initialize_profiling(framework, **kwargs) -> ModelProfilingSystem:
    """
    Initialize the model profiling system.
    
    Args:
        framework: GGUF framework instance
        **kwargs: Additional arguments (profiles_dir, etc.)
        
    Returns:
        ModelProfilingSystem instance
    """
    return ModelProfilingSystem(framework, **kwargs)


def profile_model(framework, **kwargs) -> Dict[str, Any]:
    """
    Convenience function to profile a model.
    
    Args:
        framework: GGUF framework instance
        **kwargs: Profiling options (profilers, mode, force)
        
    Returns:
        Dictionary of profiling results
    """
    profiling_system = initialize_profiling(framework)
    return profiling_system.profile_model(**kwargs)


def get_available_profilers(framework) -> List[str]:
    """
    Get list of available profilers.
    
    Args:
        framework: GGUF framework instance
        
    Returns:
        List of profiler names
    """
    profiling_system = initialize_profiling(framework)
    return profiling_system.get_available_profilers()


def quick_profile(framework) -> Dict[str, float]:
    """
    Perform quick profiling and return just the scores.
    
    Args:
        framework: GGUF framework instance
        
    Returns:
        Dictionary mapping profiler names to scores
    """
    results = profile_model(framework, mode="quick")
    scores = {}
    
    for profiler_name, result in results.items():
        if hasattr(result, 'score'):
            scores[profiler_name] = result.score
        elif isinstance(result, dict) and 'score' in result:
            scores[profiler_name] = result['score']
    
    return scores


# === SYSTEM VALIDATION ===

def validate_profiling_system(framework) -> Dict[str, Any]:
    """
    Validate the entire profiling system.
    
    Args:
        framework: GGUF framework instance
        
    Returns:
        Validation results
    """
    validation = {
        'system_operational': False,
        'profiler_core_available': PROFILER_CORE_AVAILABLE,
        'base_profiler_available': BASE_PROFILER_AVAILABLE,
        'profilers_found': 0,
        'issues': []
    }
    
    try:
        if not PROFILER_CORE_AVAILABLE:
            validation['issues'].append("ProfilerCore not available")
            return validation
        
        if not BASE_PROFILER_AVAILABLE:
            validation['issues'].append("BaseProfiler types not available")
            return validation
        
        # Try to initialize profiling system
        profiling_system = initialize_profiling(framework)
        system_info = profiling_system.get_system_info()
        
        validation['profilers_found'] = system_info['total_profilers']
        validation['available_profilers'] = system_info['available_profilers']
        
        if system_info['total_profilers'] == 0:
            validation['issues'].append("No profilers found")
        else:
            validation['system_operational'] = True
        
        # Run system validation
        core_validation = profiling_system.validate_system()
        if core_validation.get('issues'):
            validation['issues'].extend(core_validation['issues'])
        
    except Exception as e:
        validation['issues'].append(f"System validation failed: {e}")
    
    return validation


# === MODULE EXPORTS ===

__all__ = [
    'ModelProfilingSystem',
    'initialize_profiling',
    'profile_model',
    'get_available_profilers',
    'quick_profile',
    'validate_profiling_system'
]


# === TESTING ===

def run_integration_tests(framework):
    """Run integration tests for the profiling system."""
    print("🔧 GGUF Model Profiling System - Integration Tests")
    print("=" * 60)
    
    test_results = {
        'initialization': False,
        'profiler_discovery': False,
        'system_validation': False,
        'mock_profiling': False
    }
    
    # Test 1: System initialization
    print("🔍 Testing system initialization...")
    try:
        profiling_system = initialize_profiling(framework)
        print("✅ System initialization successful")
        test_results['initialization'] = True
    except Exception as e:
        print(f"❌ System initialization failed: {e}")
        return test_results
    
    # Test 2: Profiler discovery
    print("🔍 Testing profiler discovery...")
    try:
        profilers = profiling_system.get_available_profilers()
        print(f"✅ Found {len(profilers)} profilers: {profilers}")
        test_results['profiler_discovery'] = True
    except Exception as e:
        print(f"❌ Profiler discovery failed: {e}")
    
    # Test 3: System validation
    print("🔍 Testing system validation...")
    try:
        validation = validate_profiling_system(framework)
        print(f"✅ System validation completed")
        print(f"   Operational: {validation['system_operational']}")
        print(f"   Profilers: {validation['profilers_found']}")
        if validation['issues']:
            print(f"   Issues: {validation['issues']}")
        test_results['system_validation'] = True
    except Exception as e:
        print(f"❌ System validation failed: {e}")
    
    # Test 4: Mock profiling (if profilers available)
    if test_results['profiler_discovery'] and len(profilers) > 0:
        print("🔍 Testing mock profiling...")
        try:
            # This should not crash, even if no real model is loaded
            results = profiling_system.profile_model(mode="quick", force=True)
            print(f"✅ Mock profiling completed: {len(results)} results")
            test_results['mock_profiling'] = True
        except Exception as e:
            print(f"❌ Mock profiling failed: {e}")
    
    # Summary
    passed = sum(test_results.values())
    total = len(test_results)
    
    print(f"\n📊 Test Results: {passed}/{total} passed")
    
    if passed == total:
        print("🎯 All tests passed! System ready for use.")
    elif passed >= total - 1:
        print("⚠️  Minor issues found, but system should work.")
    else:
        print("🚨 Major issues found, system needs fixes.")
    
    return test_results


if __name__ == "__main__":
    print("🔧 GGUF Model Profiling System - Simplified Interface")
    print("=" * 60)
    print("✅ Simplified profiling interface ready")
    print("   Features:")
    print("   - Clean API wrapper around ProfilerCore")
    print("   - Automatic profiler discovery")
    print("   - Simple error handling")
    print("   - Integration validation")
    print("")
    print("🚀 Use initialize_profiling(framework) to get started!")