"""
profile_storage_fixed.py - GGUF Framework Profile Storage System (PROPERLY FIXED)

Fixed version of ProfileStorage that properly handles ProfilerResult objects
and other complex data types through proper serialization methods.

Key Fixes:
- Uses to_dict() methods instead of __dict__ for proper serialization
- Handles ProfilerResult objects automatically
- Supports both objects and dictionaries seamlessly
- Proper error handling for serialization issues
- Type-safe deserialization with from_dict() methods

Author: GGUF Framework Project
Version: 2.1.0 (PROPERLY FIXED)
"""

import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import threading

# Add project paths
sys.path.insert(0, "O:/SPPE/Analytics/Scripts")
import setup_paths

from llm.gguf.gguf_types import ProfilerResult, ModelInfo, BaseTaskMetrics
from llm.gguf.exceptions import GGUFError, handle_error, ErrorStrategy

logger = logging.getLogger(__name__)


class ProfileStorage:
    """
    Fixed persistent storage for model profiles with proper serialization.
    
    This version properly handles ProfilerResult objects and other complex types
    by using their to_dict() methods instead of accessing __dict__ directly.
    """
    
    def __init__(self, profiles_dir: Optional[str] = None):
        """
        Initialize profile storage.
        
        Args:
            profiles_dir: Directory for storing profiles (default: ./profiles/)
        """
        self.logger = logging.getLogger(__name__)
        
        # Set up storage directory
        if profiles_dir:
            self.storage_dir = Path(profiles_dir)
        else:
            self.storage_dir = Path('./profiles')
        
        # Ensure directory exists
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        
        # Storage file
        self.profiles_file = self.storage_dir / 'model_profiles.json'
        
        # Thread safety
        self._lock = threading.RLock()
        
        # Initialize empty profiles file if it doesn't exist
        if not self.profiles_file.exists():
            self._save_profiles({})
        
        self.logger.info(f"ProfileStorage initialized: {self.storage_dir}")
    
    def store_profile(self, model_id: str, profiler_name: str, 
                     result: Union[ProfilerResult, Dict[str, Any], Any]) -> bool:
        """
        Store a profiler result for a model with proper serialization.
        
        Args:
            model_id: Unique model identifier
            profiler_name: Name of the profiler
            result: ProfilerResult object, dict, or any serializable data
            
        Returns:
            bool: True if storage was successful
        """
        try:
            with self._lock:
                # Load existing profiles
                profiles = self._load_profiles()
                
                # Initialize model entry if not exists
                if model_id not in profiles:
                    profiles[model_id] = {
                        'created_at': datetime.now().isoformat(),
                        'profiler_results': {}
                    }
                
                # Convert result to serializable dictionary
                result_data = self._serialize_result(result)
                
                # Add storage metadata
                result_data.update({
                    'profiler_name': profiler_name,
                    'timestamp': time.time(),
                    'stored_at': datetime.now().isoformat()
                })
                
                # Store the result
                profiles[model_id]['profiler_results'][profiler_name] = result_data
                profiles[model_id]['last_updated'] = datetime.now().isoformat()
                
                # Save to file
                self._save_profiles(profiles)
                
                self.logger.debug(f"Stored profile: {model_id}/{profiler_name}")
                return True
                
        except Exception as e:
            self.logger.error(f"Failed to store profile: {e}")
            return False
    
    def _serialize_result(self, result: Union[ProfilerResult, Dict[str, Any], Any]) -> Dict[str, Any]:
        """
        Properly serialize a result object to a dictionary.
        
        Args:
            result: Result object to serialize
            
        Returns:
            Dict: Serialized result data
        """
        # Handle ProfilerResult objects
        if isinstance(result, ProfilerResult):
            return result.to_dict()
        
        # Handle objects with to_dict() method
        elif hasattr(result, 'to_dict') and callable(getattr(result, 'to_dict')):
            return result.to_dict()
        
        # Handle dictionaries
        elif isinstance(result, dict):
            return self._deep_serialize_dict(result)
        
        # Handle other types with __dict__
        elif hasattr(result, '__dict__'):
            raw_dict = result.__dict__.copy()
            return self._deep_serialize_dict(raw_dict)
        
        # Handle primitive types
        else:
            return {'raw_result': self._serialize_value(result)}
    
    def _deep_serialize_dict(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Recursively serialize a dictionary, handling nested objects.
        
        Args:
            data: Dictionary to serialize
            
        Returns:
            Dict: Deeply serialized dictionary
        """
        result = {}
        for key, value in data.items():
            result[key] = self._serialize_value(value)
        return result
    
    def _serialize_value(self, value: Any) -> Any:
        """
        Serialize a single value, handling various types.
        
        Args:
            value: Value to serialize
            
        Returns:
            Serialized value
        """
        # Handle None
        if value is None:
            return None
        
        # Handle primitive JSON types
        if isinstance(value, (str, int, float, bool)):
            return value
        
        # Handle datetime objects
        if isinstance(value, datetime):
            return value.isoformat()
        
        # Handle enums
        if hasattr(value, 'value'):
            return value.value
        
        # Handle lists
        if isinstance(value, list):
            return [self._serialize_value(item) for item in value]
        
        # Handle dictionaries
        if isinstance(value, dict):
            return self._deep_serialize_dict(value)
        
        # Handle objects with to_dict()
        if hasattr(value, 'to_dict') and callable(getattr(value, 'to_dict')):
            return value.to_dict()
        
        # Handle objects with __dict__
        if hasattr(value, '__dict__'):
            return self._deep_serialize_dict(value.__dict__)
        
        # Fallback: convert to string
        return str(value)
    
    def load_profile(self, model_id: str, profiler_name: str) -> Optional[Dict[str, Any]]:
        """
        Load a specific profiler result for a model.
        
        Args:
            model_id: Model identifier
            profiler_name: Profiler name
            
        Returns:
            Dict with profiler result or None if not found
        """
        try:
            profiles = self._load_profiles()
            
            if model_id in profiles:
                profiler_results = profiles[model_id].get('profiler_results', {})
                return profiler_results.get(profiler_name)
            
            return None
            
        except Exception as e:
            self.logger.error(f"Failed to load profile {model_id}/{profiler_name}: {e}")
            return None
    
    def load_profile_as_object(self, model_id: str, profiler_name: str) -> Optional[ProfilerResult]:
        """
        Load a profiler result and convert it back to a ProfilerResult object.
        
        Args:
            model_id: Model identifier
            profiler_name: Profiler name
            
        Returns:
            ProfilerResult object or None if not found
        """
        try:
            profile_data = self.load_profile(model_id, profiler_name)
            if profile_data is None:
                return None
            
            # Try to reconstruct ProfilerResult from stored data
            if 'profiler_name' in profile_data and 'metrics' in profile_data:
                return ProfilerResult.from_dict(profile_data)
            
            return None
            
        except Exception as e:
            self.logger.error(f"Failed to load profile as object {model_id}/{profiler_name}: {e}")
            return None
    
    def get_model_profiles(self, model_id: str) -> Dict[str, Any]:
        """
        Get all profiler results for a model.
        
        Args:
            model_id: Model identifier
            
        Returns:
            Dict with all profiler results for the model
        """
        try:
            profiles = self._load_profiles()
            
            if model_id in profiles:
                return profiles[model_id].get('profiler_results', {})
            
            return {}
            
        except Exception as e:
            self.logger.error(f"Failed to get model profiles for {model_id}: {e}")
            return {}
    
    def list_models(self) -> List[str]:
        """
        List all models with stored profiles.
        
        Returns:
            List of model IDs
        """
        try:
            profiles = self._load_profiles()
            return list(profiles.keys())
            
        except Exception as e:
            self.logger.error(f"Failed to list models: {e}")
            return []
    
    def list_profilers(self, model_id: str) -> List[str]:
        """
        List all profilers that have results for a model.
        
        Args:
            model_id: Model identifier
            
        Returns:
            List of profiler names
        """
        try:
            model_profiles = self.get_model_profiles(model_id)
            return list(model_profiles.keys())
            
        except Exception as e:
            self.logger.error(f"Failed to list profilers for {model_id}: {e}")
            return []
    
    def delete_profile(self, model_id: str, profiler_name: Optional[str] = None) -> bool:
        """
        Delete a profile or all profiles for a model.
        
        Args:
            model_id: Model identifier
            profiler_name: Specific profiler to delete (None = delete all for model)
            
        Returns:
            bool: True if deletion was successful
        """
        try:
            with self._lock:
                profiles = self._load_profiles()
                
                if model_id not in profiles:
                    return False
                
                if profiler_name is None:
                    # Delete entire model entry
                    del profiles[model_id]
                    self.logger.info(f"Deleted all profiles for model: {model_id}")
                else:
                    # Delete specific profiler result
                    profiler_results = profiles[model_id].get('profiler_results', {})
                    if profiler_name in profiler_results:
                        del profiler_results[profiler_name]
                        profiles[model_id]['last_updated'] = datetime.now().isoformat()
                        self.logger.info(f"Deleted profile: {model_id}/{profiler_name}")
                    else:
                        return False
                
                self._save_profiles(profiles)
                return True
                
        except Exception as e:
            self.logger.error(f"Failed to delete profile: {e}")
            return False
    
    def get_storage_stats(self) -> Dict[str, Any]:
        """
        Get storage statistics.
        
        Returns:
            Dict with storage stats
        """
        try:
            profiles = self._load_profiles()
            
            total_models = len(profiles)
            total_profiles = 0
            profilers_used = set()
            
            for model_data in profiles.values():
                profiler_results = model_data.get('profiler_results', {})
                total_profiles += len(profiler_results)
                profilers_used.update(profiler_results.keys())
            
            # File size
            file_size_mb = 0.0
            if self.profiles_file.exists():
                file_size_mb = self.profiles_file.stat().st_size / (1024 * 1024)
            
            return {
                'total_models': total_models,
                'total_profiles': total_profiles,
                'unique_profilers': len(profilers_used),
                'profilers_used': sorted(list(profilers_used)),
                'storage_file_mb': round(file_size_mb, 2),
                'storage_directory': str(self.storage_dir)
            }
            
        except Exception as e:
            self.logger.error(f"Failed to get storage stats: {e}")
            return {}
    
    def _load_profiles(self) -> Dict[str, Any]:
        """Load all profiles from storage file."""
        try:
            if self.profiles_file.exists():
                with open(self.profiles_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            return {}
            
        except Exception as e:
            self.logger.error(f"Failed to load profiles: {e}")
            return {}
    
    def _save_profiles(self, profiles: Dict[str, Any]) -> None:
        """Save all profiles to storage file with proper error handling."""
        try:
            # Ensure all data is serializable before attempting to save
            serializable_profiles = self._deep_serialize_dict(profiles)
            
            with open(self.profiles_file, 'w', encoding='utf-8') as f:
                json.dump(serializable_profiles, f, indent=2, ensure_ascii=False)
                
        except Exception as e:
            self.logger.error(f"Failed to save profiles: {e}")
            raise
    
    def validate_storage(self) -> Dict[str, Any]:
        """
        Validate the storage system and return diagnostics.
        
        Returns:
            Dict with validation results
        """
        validation = {
            'storage_directory_exists': self.storage_dir.exists(),
            'storage_file_exists': self.profiles_file.exists(),
            'can_read_profiles': False,
            'can_write_profiles': False,
            'profile_count': 0,
            'issues': []
        }
        
        # Test reading
        try:
            profiles = self._load_profiles()
            validation['can_read_profiles'] = True
            validation['profile_count'] = len(profiles)
        except Exception as e:
            validation['issues'].append(f"Cannot read profiles: {e}")
        
        # Test writing
        try:
            test_profiles = {'test': {'created_at': datetime.now().isoformat()}}
            self._save_profiles(test_profiles)
            validation['can_write_profiles'] = True
            
            # Clean up test data
            if validation['profile_count'] == 0:
                self._save_profiles({})
        except Exception as e:
            validation['issues'].append(f"Cannot write profiles: {e}")
        
        return validation


# Convenience function
def create_profile_storage(profiles_dir: Optional[str] = None) -> ProfileStorage:
    """
    Create a ProfileStorage instance.
    
    Args:
        profiles_dir: Directory for storing profiles
        
    Returns:
        ProfileStorage instance
    """
    return ProfileStorage(profiles_dir)


# Testing function
def test_profile_storage():
    """Test the fixed profile storage functionality."""
    print("🔧 Testing Fixed ProfileStorage...")
    
    # Import required types
    from llm.gguf.gguf_types import BaseTaskMetrics, ProfilerResult, ProfilerTier
    
    # Create temporary storage
    import tempfile
    with tempfile.TemporaryDirectory() as temp_dir:
        storage = ProfileStorage(temp_dir)
        
        # Create a proper ProfilerResult object
        metrics = BaseTaskMetrics(
            success_rate=0.85,
            response_time_ms=150.0,
            error_rate=0.15,
            quality_score=0.78
        )
        
        test_result = ProfilerResult(
            profiler_name="test_profiler",
            metrics=metrics,
            tier=ProfilerTier.BASIC,
            success=True,
            metadata={"test_count": 10}
        )
        
        # Test storing ProfilerResult object directly
        success = storage.store_profile('test_model', 'test_profiler', test_result)
        assert success, "Profile storage should succeed"
        
        # Test loading the profile
        loaded = storage.load_profile('test_model', 'test_profiler')
        assert loaded is not None, "Profile should be loadable"
        assert loaded['profiler_name'] == 'test_profiler', "Profile data should be preserved"
        
        # Test loading as object
        loaded_obj = storage.load_profile_as_object('test_model', 'test_profiler')
        assert loaded_obj is not None, "Should be able to load as ProfilerResult object"
        assert loaded_obj.profiler_name == 'test_profiler', "Object reconstruction should work"
        
        # Test listing
        models = storage.list_models()
        assert 'test_model' in models, "Model should be listed"
        
        profilers = storage.list_profilers('test_model')
        assert 'test_profiler' in profilers, "Profiler should be listed"
        
        # Test stats
        stats = storage.get_storage_stats()
        assert stats['total_models'] == 1, "Should show 1 model"
        assert stats['total_profiles'] == 1, "Should show 1 profile"
        
        # Test validation
        validation = storage.validate_storage()
        assert validation['can_read_profiles'], "Should be able to read profiles"
        assert validation['can_write_profiles'], "Should be able to write profiles"
        
        print("✅ Fixed ProfileStorage tests passed!")


if __name__ == "__main__":
    test_profile_storage()