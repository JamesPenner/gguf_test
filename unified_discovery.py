"""
unified_discovery.py - Unified Model and Profiler Discovery System

Part of the GGUF Framework project.
Implements unified discovery following the tiered profiling and preset-driven architecture.

Key Features:
- Unified discovery interface for models and profilers
- Built-in caching with configurable duration
- Enhanced performance with optimized searching
- Model metadata extraction (architecture, quantization)
- Profiler module discovery and validation
- Integration with GGUF configuration system

Integration:
- Integrates with GGUFFramework for automatic model discovery
- Works with ProfilerCoordinator for profiler discovery
- Uses standard GGUF error handling patterns

Author: GGUF Framework Project
Version: 1.0.0
"""

import sys
sys.path.insert(0, "O:/SPPE/Analytics/Scripts")
import setup_paths

import logging
from typing import Dict, List, Optional, Any, Union, Set, Tuple
from dataclasses import dataclass, field
from pathlib import Path
import json
import time
import os
import re
import hashlib
from datetime import datetime
from abc import ABC, abstractmethod

# Project imports (adjust based on file location)
from llm.gguf.gguf_types import GGUFResponse, ModelInfo, ProfilerResult
from llm.gguf.exceptions import GGUFError, handle_error, ErrorStrategy
from llm.gguf.utils import validate_json_file, ensure_directory_exists

logger = logging.getLogger(__name__)

# Try to import GGUF configuration system if available
try:
    from llm.gguf.config import config as gguf_config
    GGUF_CONFIG_AVAILABLE = True
    logger.debug("GGUF configuration system loaded")
except ImportError:
    GGUF_CONFIG_AVAILABLE = False
    gguf_config = None
    logger.debug("GGUF configuration system not available, using defaults")


@dataclass
class ProfilerInfo:
    """Information about a discovered profiler."""
    name: str
    path: str
    module_name: str
    is_valid: bool = True
    description: Optional[str] = None
    version: Optional[str] = None
    tier: Optional[str] = None


@dataclass
class DiscoveryConfig:
    """Configuration for unified discovery with GGUF config integration."""
    # Model discovery settings
    model_search_paths: Optional[List[str]] = None
    model_extensions: Optional[Set[str]] = None
    max_models: Optional[int] = None
    min_size_mb: Optional[float] = None
    max_size_mb: Optional[float] = None
    
    # Profiler discovery settings  
    profiler_search_paths: Optional[List[str]] = None
    
    # Performance settings
    enable_caching: bool = True
    cache_duration_seconds: int = 300  # 5 minutes
    
    # Discovery behavior
    parallel_discovery: bool = False  # Future enhancement - not implemented yet
    validate_models: bool = True      # Verify model files are readable
    use_gguf_config: bool = True     # Whether to use GGUF config if available
    
    def __post_init__(self):
        """Initialize configuration with GGUF config integration."""
        if self.use_gguf_config and GGUF_CONFIG_AVAILABLE and gguf_config:
            self._integrate_gguf_config()
    
    def _integrate_gguf_config(self):
        """Integrate settings from GGUF configuration system."""
        try:
            # Get discovery settings from GGUF config
            discovery_settings = getattr(gguf_config, 'discovery_settings', {})
            
            # Model search paths from GGUF config
            if self.model_search_paths is None:
                config_roots = getattr(gguf_config, 'get_validated_model_roots', lambda: [])()
                if config_roots:
                    self.model_search_paths = config_roots
                    logger.debug(f"Using GGUF config model search paths: {config_roots}")
            
            # Model extensions from GGUF config
            if self.model_extensions is None:
                config_extensions = discovery_settings.get("extensions", [".gguf", ".ggml", ".bin"])
                self.model_extensions = set(config_extensions)
                logger.debug(f"Using GGUF config extensions: {config_extensions}")
            
            # Size limits from GGUF config
            if self.min_size_mb is None:
                self.min_size_mb = discovery_settings.get("min_size_mb", 0.1)
            
            if self.max_size_mb is None:
                config_max_size = discovery_settings.get("max_size_mb")
                if config_max_size and config_max_size > 0:
                    self.max_size_mb = config_max_size
            
            # Profiler search paths from GGUF config
            if self.profiler_search_paths is None:
                profiler_root = getattr(gguf_config, 'profiler_root', None)
                if profiler_root and os.path.exists(profiler_root):
                    profiler_dir = os.path.join(profiler_root, "profilers")
                    if os.path.exists(profiler_dir):
                        self.profiler_search_paths = [profiler_dir]
                        logger.debug(f"Using GGUF config profiler path: {profiler_dir}")
            
            logger.info("Successfully integrated GGUF configuration settings")
            
        except Exception as e:
            logger.warning(f"Failed to integrate GGUF config: {e}")
    
    def get_effective_model_paths(self) -> List[str]:
        """Get effective model search paths (config + defaults)."""
        if self.model_search_paths:
            return self.model_search_paths
        
        # Fallback to default paths
        default_paths = [
            # Windows LM Studio default
            r"C:\Users\Windows\.cache\lm-studio\models",
            # Current user LM Studio cache
            os.path.expanduser("~/.cache/lm-studio/models"),
            # Common model directories
            os.path.expanduser("~/models"),
            "./models",
            "C:/models",
            "/opt/models",
            # Current directory as fallback
            "."
        ]
        
        return [path for path in default_paths if os.path.exists(path)]


@dataclass
class CacheEntry:
    """Cache entry for discovery results."""
    data: Any
    timestamp: float
    cache_key: str


class DiscoveryCache:
    """Simple cache for discovery results without threading complexity."""
    
    def __init__(self, duration_seconds: int = 300):
        """Initialize cache with duration."""
        self.duration_seconds = duration_seconds
        self._cache: Dict[str, CacheEntry] = {}
    
    def get(self, key: str) -> Optional[Any]:
        """Get cached value if still valid."""
        try:
            if key not in self._cache:
                return None
            
            entry = self._cache[key]
            if time.time() - entry.timestamp > self.duration_seconds:
                del self._cache[key]
                return None
            
            return entry.data
        except Exception as e:
            logger.debug(f"Cache get error: {e}")
            return None
    
    def set(self, key: str, value: Any) -> None:
        """Set cached value."""
        try:
            entry = CacheEntry(data=value, timestamp=time.time(), cache_key=key)
            self._cache[key] = entry
        except Exception as e:
            logger.debug(f"Cache set error: {e}")
    
    def clear(self) -> None:
        """Clear all cached values."""
        try:
            self._cache.clear()
        except Exception as e:
            logger.debug(f"Cache clear error: {e}")


class BaseDiscovery(ABC):
    """Base class for discovery utilities."""
    
    def __init__(self, search_paths: Optional[List[str]] = None):
        """Initialize base discovery with search paths."""
        self.search_paths = search_paths or []
        self.logger = logging.getLogger(self.__class__.__name__)
    
    @abstractmethod
    def get_default_paths(self) -> List[str]:
        """Get default search paths for this discovery type."""
        pass
    
    def get_all_search_paths(self) -> List[str]:
        """Get all search paths (defaults + custom) with deduplication."""
        all_paths = self.get_default_paths() + self.search_paths
        
        # Enhanced deduplication using resolved paths
        unique_paths = []
        seen_resolved = set()
        
        for path in all_paths:
            try:
                # Normalize and resolve the path
                normalized = os.path.normpath(os.path.expanduser(path))
                resolved = os.path.abspath(normalized)
                
                # Only add if we haven't seen this resolved path before
                if resolved not in seen_resolved:
                    seen_resolved.add(resolved)
                    unique_paths.append(normalized)
                    self.logger.debug(f"Added search path: {normalized}")
                else:
                    self.logger.debug(f"Skipping duplicate search path: {path}")
            except Exception as e:
                self.logger.debug(f"Error processing search path {path}: {e}")
                # Fallback to simple string deduplication if path resolution fails
                if path not in unique_paths:
                    unique_paths.append(path)
        
        return unique_paths
    
    def validate_path(self, path: Union[str, Path]) -> bool:
        """Check if a path exists and is accessible."""
        try:
            path_obj = Path(path)
            return path_obj.exists() and path_obj.is_dir()
        except (OSError, PermissionError):
            return False


class ModelDiscovery(BaseDiscovery):
    """Discovery utility for finding GGUF model files with config integration."""
    
    def __init__(self, search_paths: Optional[List[str]] = None, 
                 extensions: Optional[Set[str]] = None,
                 config: Optional[DiscoveryConfig] = None):
        """Initialize model discovery."""
        super().__init__(search_paths)
        
        # Use config if provided, otherwise create default with GGUF integration
        self.config = config or DiscoveryConfig()
        
        # Set extensions from config or parameter
        if extensions:
            self.extensions = extensions
        elif self.config.model_extensions:
            self.extensions = self.config.model_extensions
        else:
            self.extensions = {'.gguf', '.ggml', '.bin'}
        
        logger.debug(f"ModelDiscovery initialized with extensions: {self.extensions}")
    
    def get_default_paths(self) -> List[str]:
        """Get default model search paths, incorporating GGUF config if available."""
        if hasattr(self, 'config') and self.config:
            return self.config.get_effective_model_paths()
        
        # Fallback to original defaults with proper path normalization
        default_paths = [
            # Windows LM Studio default
            r"C:\Users\Windows\.cache\lm-studio\models",
            # Current user LM Studio cache
            os.path.expanduser("~/.cache/lm-studio/models"),
            # Common model directories
            os.path.expanduser("~/models"),
            "./models",
            "C:/models",
            "/opt/models",
            # Current directory as fallback
            "."
        ]
        
        # Normalize all paths to remove duplicates
        normalized_paths = []
        seen_resolved = set()
        
        for path in default_paths:
            try:
                normalized = os.path.normpath(os.path.expanduser(path))
                resolved = os.path.abspath(normalized)
                
                if resolved not in seen_resolved:
                    seen_resolved.add(resolved)
                    normalized_paths.append(normalized)
            except Exception as e:
                logger.debug(f"Error normalizing path {path}: {e}")
                if path not in normalized_paths:
                    normalized_paths.append(path)
        
        return normalized_paths
 

    def discover_models(self, root_dir: Optional[str] = None, 
                    max_models: Optional[int] = None,
                    recursive: bool = True,
                    min_size_mb: Optional[float] = None,  # Changed to None
                    max_size_mb: Optional[float] = None) -> List[ModelInfo]:
        """Discover GGUF model files."""
        models = []
        seen_model_ids = set()
        seen_file_paths = set()
        
        # FIXED: Use explicit parameters when provided, config as fallback
        # Only use config values when parameters are None
        actual_min_size = min_size_mb if min_size_mb is not None else (self.config.min_size_mb or 0.1)
        actual_max_size = max_size_mb if max_size_mb is not None else self.config.max_size_mb
        actual_max_models = max_models if max_models is not None else self.config.max_models
        
        # Determine search directories
        if root_dir:
            search_dirs = [root_dir]
        else:
            search_dirs = self.get_all_search_paths()
        
        self.logger.info(f"Searching for models in {len(search_dirs)} directories...")
        
        for search_dir in search_dirs:
            if not self.validate_path(search_dir):
                self.logger.debug(f"Skipping invalid path: {search_dir}")
                continue
            
            self.logger.info(f"Scanning: {search_dir}")
            found_models = self._scan_directory(
                search_dir, recursive, actual_min_size, actual_max_size,
                seen_model_ids, seen_file_paths
            )
            models.extend(found_models)
            
            # Check max models limit
            if actual_max_models and len(models) >= actual_max_models:
                models = models[:actual_max_models]
                self.logger.info(f"Reached maximum model limit: {actual_max_models}")
                break
        
        self.logger.info(f"Discovery complete: {len(models)} models found")
        return models
    
    
    def _scan_directory(self, directory: str, recursive: bool, 
                       min_size_mb: float, max_size_mb: Optional[float],
                       seen_model_ids: set, seen_file_paths: set) -> List[ModelInfo]:
        """Scan a directory for model files."""
        models = []
        
        try:
            if recursive:
                for root, dirs, files in os.walk(directory):
                    # Filter out excluded directories
                    dirs[:] = [d for d in dirs if not self._should_exclude_dir(d)]
                    
                    for file in files:
                        file_path = os.path.join(root, file)
                        model = self._process_file(
                            file_path, min_size_mb, max_size_mb,
                            seen_model_ids, seen_file_paths
                        )
                        if model:
                            models.append(model)
            else:
                # Non-recursive scanning
                try:
                    for file in os.listdir(directory):
                        file_path = os.path.join(directory, file)
                        if os.path.isfile(file_path):
                            model = self._process_file(
                                file_path, min_size_mb, max_size_mb,
                                seen_model_ids, seen_file_paths
                            )
                            if model:
                                models.append(model)
                except (OSError, PermissionError) as e:
                    self.logger.warning(f"Cannot access directory {directory}: {e}")
        
        except Exception as e:
            self.logger.error(f"Error scanning directory {directory}: {e}")
        
        return models
    
    def _should_exclude_dir(self, dir_name: str) -> bool:
        """Check if directory should be excluded."""
        exclude_patterns = ["temp", "cache", ".git", "__pycache__", "node_modules"]
        return any(pattern in dir_name.lower() for pattern in exclude_patterns)
    
    def _process_file(self, file_path: str, min_size_mb: float, max_size_mb: Optional[float],
                     seen_model_ids: set, seen_file_paths: set) -> Optional[ModelInfo]:
        """Process a single file and create ModelInfo if valid."""
        # Check if already processed
        if file_path in seen_file_paths:
            return None
        
        # Check extension
        if not any(file_path.lower().endswith(ext) for ext in self.extensions):
            return None
        
        try:
            file_size = os.path.getsize(file_path)
            size_mb = file_size / (1024 * 1024)
            
            # Size filtering - ensure minimum size check is reasonable
            if size_mb < min_size_mb:
                self.logger.debug(f"File {file_path} too small: {size_mb:.3f}MB < {min_size_mb}MB")
                return None
            if max_size_mb and size_mb > max_size_mb:
                self.logger.debug(f"File {file_path} too large: {size_mb:.3f}MB > {max_size_mb}MB")
                return None
            
            # Generate unique model ID
            model_id = self._generate_model_id(file_path)
            
            # Check for duplicate model ID
            if model_id in seen_model_ids:
                self.logger.debug(f"Skipping duplicate model: {model_id}")
                return None
            
            # Parse model name for architecture/quantization
            architecture, quantization = self._parse_model_name(Path(file_path).name)
            
            # Mark as seen
            seen_model_ids.add(model_id)
            seen_file_paths.add(file_path)
            
            model_info = ModelInfo(
                name=Path(file_path).name,
                path=file_path,
                size_mb=size_mb,
                model_id=model_id,
                is_valid=True,
                architecture=architecture,
                quantization=quantization
            )
            
            self.logger.debug(f"Found model: {model_info.name} ({size_mb:.1f}MB)")
            return model_info
            
        except (OSError, PermissionError) as e:
            self.logger.warning(f"Could not process file {file_path}: {e}")
            return None
    
    def _generate_model_id(self, file_path: str) -> str:
        """Generate unique model ID from file path and size."""
        try:
            file_size = os.path.getsize(file_path)
            path_hash = hashlib.md5(file_path.encode()).hexdigest()[:8]
            return f"{Path(file_path).stem}_{file_size}_{path_hash}"
        except Exception:
            # Fallback to simple hash
            return hashlib.md5(file_path.encode()).hexdigest()
    
    def _parse_model_name(self, filename: str) -> Tuple[Optional[str], Optional[str]]:
        """Parse architecture and quantization from filename."""
        if not filename:
            return None, None
        
        # Remove extensions
        name_without_ext = filename.replace('.gguf', '').replace('.ggml', '').replace('.bin', '')
        
        # Define architecture patterns - more specific patterns first
        architecture_patterns = {
            'codellama': r'codellama[_-]?\d*',  # Must come before 'llama'
            'llama': r'(?<!code)llama[_-]?\d*',  # Negative lookbehind to avoid codellama
            'mistral': r'mistral[_-]?\d*',
            'alpaca': r'alpaca[_-]?\d*',
            'vicuna': r'vicuna[_-]?\d*',
            'wizard': r'wizard[_-]?(?:lm|coder)',
            'orca': r'orca[_-]?\d*',
            'falcon': r'falcon[_-]?\d*',
            'gpt4all': r'gpt4all[_-]?'
        }
        
        # Define quantization patterns
        quantization_patterns = [
            r'[._-]([Qq][0-9]_[0-9])',  # Q4_0, q5_1, etc.
            r'[._-]([Ff]16)',           # f16
            r'[._-]([Ff]32)',           # f32
            r'[._-]([Qq][0-9])',        # Q4, Q5, etc.
            r'[._-]([Qq][0-9]_[KkMm])', # Q4_K, Q5_M, etc.
        ]
        
        # Extract architecture
        architecture = None
        name_lower = name_without_ext.lower()
        for arch_name, pattern in architecture_patterns.items():
            if re.search(pattern, name_lower):
                architecture = arch_name
                break
        
        # Extract quantization
        quantization = None
        for pattern in quantization_patterns:
            match = re.search(pattern, name_without_ext)
            if match:
                quantization = match.group(1).upper()
                break
        
        return architecture, quantization


class ProfilerDiscovery(BaseDiscovery):
    """Discovery utility for finding profiler modules."""
    
    def __init__(self, search_paths: Optional[List[str]] = None,
                 config: Optional[DiscoveryConfig] = None):
        """Initialize profiler discovery."""
        super().__init__(search_paths)
        self.config = config or DiscoveryConfig()
    
    def get_default_paths(self) -> List[str]:
        """Get default profiler search paths."""
        if self.config.profiler_search_paths:
            return self.config.profiler_search_paths
        
        # Default profiler paths
        default_paths = [
            "./model_profiling/profilers",
            "./profilers",
            os.path.join(os.path.dirname(__file__), "model_profiling", "profilers"),
            os.path.join(os.path.dirname(__file__), "profilers"),
        ]
        
        return [path for path in default_paths if os.path.exists(path)]
    
    def discover_profilers(self) -> List[ProfilerInfo]:
        """Discover available profiler modules."""
        profilers = []
        search_dirs = self.get_all_search_paths()
        
        self.logger.info(f"Searching for profilers in {len(search_dirs)} directories...")
        
        for search_dir in search_dirs:
            if not self.validate_path(search_dir):
                continue
            
            self.logger.debug(f"Scanning profiler directory: {search_dir}")
            found_profilers = self._scan_profiler_directory(search_dir)
            profilers.extend(found_profilers)
        
        self.logger.info(f"Discovery complete: {len(profilers)} profilers found")
        return profilers
    
    def _scan_profiler_directory(self, directory: str) -> List[ProfilerInfo]:
        """Scan directory for profiler modules."""
        profilers = []
        
        try:
            # Look for basic and expert profiler subdirectories
            for tier in ['basic', 'expert']:
                tier_dir = os.path.join(directory, tier)
                if os.path.exists(tier_dir):
                    tier_profilers = self._scan_tier_directory(tier_dir, tier)
                    profilers.extend(tier_profilers)
            
            # Also scan the main directory for standalone profilers
            standalone_profilers = self._scan_tier_directory(directory, 'standalone')
            profilers.extend(standalone_profilers)
            
        except Exception as e:
            self.logger.error(f"Error scanning profiler directory {directory}: {e}")
        
        return profilers
    
    def _scan_tier_directory(self, directory: str, tier: str) -> List[ProfilerInfo]:
        """Scan a tier directory for profiler files."""
        profilers = []
        
        try:
            for file in os.listdir(directory):
                if file.endswith('_profiler.py') and not file.startswith('__'):
                    file_path = os.path.join(directory, file)
                    profiler = self._process_profiler_file(file_path, tier)
                    if profiler:
                        profilers.append(profiler)
        except (OSError, PermissionError) as e:
            self.logger.warning(f"Cannot access profiler directory {directory}: {e}")
        
        return profilers
    
    def _process_profiler_file(self, file_path: str, tier: str) -> Optional[ProfilerInfo]:
        """Process a profiler file and create ProfilerInfo."""
        try:
            filename = Path(file_path).name
            profiler_name = filename.replace('_profiler.py', '').replace('.py', '')
            
            # Generate module name
            module_name = f"model_profiling.profilers.{tier}.{profiler_name}_profiler"
            
            # Extract metadata
            description, version = self._extract_profiler_metadata(file_path)
            
            profiler_info = ProfilerInfo(
                name=profiler_name,
                path=file_path,
                module_name=module_name,
                is_valid=True,
                description=description,
                version=version,
                tier=tier
            )
            
            self.logger.debug(f"Found profiler: {profiler_name} ({tier})")
            return profiler_info
            
        except Exception as e:
            self.logger.warning(f"Error processing profiler file {file_path}: {e}")
            return None
    
    def _extract_profiler_metadata(self, file_path: str) -> Tuple[Optional[str], Optional[str]]:
        """Extract description and version from profiler file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read(1000)  # Read first 1000 characters
            
            # Look for description in docstring
            description = None
            if '"""' in content:
                start = content.find('"""') + 3
                end = content.find('"""', start)
                if end != -1:
                    description = content[start:end].strip()
            
            # Look for version
            version = None
            if 'version' in content.lower():
                for line in content.split('\n'):
                    if 'version' in line.lower() and '=' in line:
                        version = line.split('=')[1].strip().strip('"\'')
                        break
            
            return description, version
        
        except Exception:
            return None, None


class UnifiedDiscovery:
    """
    Unified discovery system that provides a single interface for finding
    both models and profilers with enhanced caching and performance.
    """
    
    def __init__(self, config: Optional[DiscoveryConfig] = None):
        """Initialize unified discovery system."""
        self.config = config or DiscoveryConfig()
        self.cache = DiscoveryCache(self.config.cache_duration_seconds)
        
        # Create discovery instances
        self.model_discovery = ModelDiscovery(
            search_paths=self.config.model_search_paths,
            extensions=self.config.model_extensions,
            config=self.config
        )
        
        self.profiler_discovery = ProfilerDiscovery(
            search_paths=self.config.profiler_search_paths,
            config=self.config
        )
        
        config_source = "GGUF config" if (self.config.use_gguf_config and GGUF_CONFIG_AVAILABLE) else "defaults"
        logger.info(f"UnifiedDiscovery initialized with {config_source}, "
                   f"caching={'enabled' if self.config.enable_caching else 'disabled'}")
    
    def find_models(self, root_dir: Optional[str] = None, 
                   refresh_cache: bool = False) -> List[ModelInfo]:
        """Find models with caching support."""
        # Generate cache key
        cache_key = f"models_{root_dir or 'all'}_{hash(tuple(self.model_discovery.get_all_search_paths()))}"
        
        # Try cache first
        if self.config.enable_caching and not refresh_cache:
            cached_models = self.cache.get(cache_key)
            if cached_models is not None:
                logger.debug(f"Using cached models: {len(cached_models)} found")
                return cached_models
        
        # Discover models
        logger.info("Starting model discovery...")
        start_time = time.time()
        
        try:
            models = self.model_discovery.discover_models(
                root_dir=root_dir,
                max_models=self.config.max_models,
                min_size_mb=self.config.min_size_mb or 0.1,
                max_size_mb=self.config.max_size_mb
            )
            
            discovery_time = time.time() - start_time
            logger.info(f"Model discovery completed in {discovery_time:.2f}s: {len(models)} models found")
            
            # Cache results
            if self.config.enable_caching:
                self.cache.set(cache_key, models)
            
            return models
            
        except Exception as e:
            error_msg = f"Model discovery failed: {e}"
            logger.error(error_msg)
            return handle_error(ErrorStrategy.GRACEFUL, 
                              GGUFError(error_msg), 
                              default_return=[], 
                              context="find_models")
    
    def find_profilers(self, refresh_cache: bool = False) -> List[ProfilerInfo]:
        """Find profilers with caching support."""
        cache_key = f"profilers_{hash(tuple(self.profiler_discovery.get_all_search_paths()))}"
        
        # Try cache first
        if self.config.enable_caching and not refresh_cache:
            cached_profilers = self.cache.get(cache_key)
            if cached_profilers is not None:
                logger.debug(f"Using cached profilers: {len(cached_profilers)} found")
                return cached_profilers
        
        # Discover profilers
        logger.info("Starting profiler discovery...")
        start_time = time.time()
        
        try:
            profilers = self.profiler_discovery.discover_profilers()
            
            discovery_time = time.time() - start_time
            logger.info(f"Profiler discovery completed in {discovery_time:.2f}s: {len(profilers)} profilers found")
            
            # Cache results
            if self.config.enable_caching:
                self.cache.set(cache_key, profilers)
            
            return profilers
            
        except Exception as e:
            error_msg = f"Profiler discovery failed: {e}"
            logger.error(error_msg)
            return handle_error(ErrorStrategy.GRACEFUL, 
                              GGUFError(error_msg), 
                              default_return=[], 
                              context="find_profilers")
    
    def find_profilers(self, refresh_cache: bool = False) -> List[ProfilerInfo]:
        """Find profilers with caching support."""
        cache_key = f"profilers_{hash(tuple(self.profiler_discovery.get_all_search_paths()))}"
        
        # Try cache first
        if self.config.enable_caching and not refresh_cache:
            cached_profilers = self.cache.get(cache_key)
            if cached_profilers is not None:
                logger.debug(f"Using cached profilers: {len(cached_profilers)} found")
                return cached_profilers
        
        # Discover profilers
        logger.info("Starting profiler discovery...")
        start_time = time.time()
        
        try:
            profilers = self.profiler_discovery.discover_profilers()
            
            discovery_time = time.time() - start_time
            logger.info(f"Profiler discovery completed in {discovery_time:.2f}s: {len(profilers)} profilers found")
            
            # Cache results
            if self.config.enable_caching:
                self.cache.set(cache_key, profilers)
            
            return profilers
            
        except Exception as e:
            error_msg = f"Model discovery failed: {e}"
            logger.error(error_msg)
            return handle_error(ErrorStrategy.GRACEFUL, 
                              GGUFError(error_msg), 
                              default_return=[], 
                              context="find_models")
    
    def get_model_by_name(self, model_name: str) -> Optional[ModelInfo]:
        """Get specific model by name."""
        models = self.find_models()
        for model in models:
            if model.name == model_name or model.model_id == model_name:
                return model
        return None
    
    def get_model_by_path(self, model_path: str) -> Optional[ModelInfo]:
        """Get specific model by path."""
        models = self.find_models()
        normalized_path = os.path.normpath(os.path.abspath(model_path))
        
        for model in models:
            model_normalized_path = os.path.normpath(os.path.abspath(model.path))
            if model_normalized_path == normalized_path:
                return model
        return None
    
    def get_profilers_by_tier(self, tier: str) -> List[ProfilerInfo]:
        """Get profilers filtered by tier."""
        profilers = self.find_profilers()
        return [p for p in profilers if p.tier == tier]
    
    def validate_model_file(self, file_path: str) -> bool:
        """Validate that a file is a proper model file."""
        try:
            if not os.path.exists(file_path):
                return False
            
            # Check extension
            valid_extensions = self.config.model_extensions or {'.gguf', '.ggml', '.bin'}
            if not any(file_path.lower().endswith(ext) for ext in valid_extensions):
                return False
            
            # Check size
            file_size = os.path.getsize(file_path)
            size_mb = file_size / (1024 * 1024)
            min_size = self.config.min_size_mb or 0.001  # Very small default for testing
            
            if size_mb < min_size:
                return False
            
            if self.config.max_size_mb and size_mb > self.config.max_size_mb:
                return False
            
            return True
            
        except Exception as e:
            logger.debug(f"Model validation error for {file_path}: {e}")
            return False
    
    def get_discovery_stats(self) -> Dict[str, Any]:
        """Get discovery statistics and health information."""
        stats = {
            "config": {
                "caching_enabled": self.config.enable_caching,
                "cache_duration": self.config.cache_duration_seconds,
                "gguf_config_available": GGUF_CONFIG_AVAILABLE,
                "gguf_config_used": self.config.use_gguf_config and GGUF_CONFIG_AVAILABLE
            },
            "search_paths": {
                "model_paths": self.model_discovery.get_all_search_paths(),
                "profiler_paths": self.profiler_discovery.get_all_search_paths()
            },
            "cache_stats": {
                "entries": len(self.cache._cache) if hasattr(self.cache, '_cache') else 0
            }
        }
        
        # Add model discovery stats
        try:
            models = self.find_models()
            stats["models"] = {
                "total_found": len(models),
                "by_architecture": self._group_models_by_architecture(models),
                "by_quantization": self._group_models_by_quantization(models),
                "size_range_mb": self._get_model_size_range(models)
            }
        except Exception as e:
            stats["models"] = {"error": str(e)}
        
        # Add profiler discovery stats
        try:
            profilers = self.find_profilers()
            stats["profilers"] = {
                "total_found": len(profilers),
                "by_tier": self._group_profilers_by_tier(profilers)
            }
        except Exception as e:
            stats["profilers"] = {"error": str(e)}
        
        return stats
    
    def _group_models_by_architecture(self, models: List[ModelInfo]) -> Dict[str, int]:
        """Group models by architecture."""
        arch_counts = {}
        for model in models:
            arch = model.architecture or "unknown"
            arch_counts[arch] = arch_counts.get(arch, 0) + 1
        return arch_counts
    
    def _group_models_by_quantization(self, models: List[ModelInfo]) -> Dict[str, int]:
        """Group models by quantization."""
        quant_counts = {}
        for model in models:
            quant = model.quantization or "unknown"
            quant_counts[quant] = quant_counts.get(quant, 0) + 1
        return quant_counts
    
    def _get_model_size_range(self, models: List[ModelInfo]) -> Dict[str, float]:
        """Get model size range statistics."""
        if not models:
            return {"min": 0, "max": 0, "average": 0}
        
        sizes = [model.size_mb for model in models]
        return {
            "min": min(sizes),
            "max": max(sizes),
            "average": sum(sizes) / len(sizes)
        }
    
    def _group_profilers_by_tier(self, profilers: List[ProfilerInfo]) -> Dict[str, int]:
        """Group profilers by tier."""
        tier_counts = {}
        for profiler in profilers:
            tier = profiler.tier or "unknown"
            tier_counts[tier] = tier_counts.get(tier, 0) + 1
        return tier_counts
    
    def clear_cache(self) -> None:
        """Clear all cached discovery results."""
        self.cache.clear()
        logger.info("Discovery cache cleared")
    
    def refresh_all(self) -> Dict[str, Any]:
        """Refresh all discovery results and return summary."""
        logger.info("Refreshing all discovery results...")
        
        # Clear cache
        self.clear_cache()
        
        # Rediscover everything
        start_time = time.time()
        models = self.find_models(refresh_cache=True)
        profilers = self.find_profilers(refresh_cache=True)
        total_time = time.time() - start_time
        
        summary = {
            "refresh_time_seconds": total_time,
            "models_found": len(models),
            "profilers_found": len(profilers),
            "timestamp": datetime.now().isoformat()
        }
        
        logger.info(f"Discovery refresh completed in {total_time:.2f}s: "
                   f"{len(models)} models, {len(profilers)} profilers")
        
        return summary


# Convenience functions for backward compatibility and ease of use
def create_unified_discovery(config: Optional[Dict[str, Any]] = None) -> UnifiedDiscovery:
    """Create a UnifiedDiscovery instance with optional configuration."""
    if config:
        # Convert dict config to DiscoveryConfig
        discovery_config = DiscoveryConfig(
            model_search_paths=config.get('model_search_paths'),
            model_extensions=set(config.get('model_extensions', ['.gguf', '.ggml', '.bin'])),
            max_models=config.get('max_models'),
            min_size_mb=config.get('min_size_mb'),
            max_size_mb=config.get('max_size_mb'),
            profiler_search_paths=config.get('profiler_search_paths'),
            enable_caching=config.get('enable_caching', True),
            cache_duration_seconds=config.get('cache_duration_seconds', 300),
            validate_models=config.get('validate_models', True),
            use_gguf_config=config.get('use_gguf_config', True)
        )
    else:
        discovery_config = None
    
    return UnifiedDiscovery(discovery_config)


def discover_models(search_paths: Optional[List[str]] = None,
                   max_models: Optional[int] = None) -> List[ModelInfo]:
    """Quick function to discover models with minimal configuration."""
    config = DiscoveryConfig(model_search_paths=search_paths, max_models=max_models)
    discovery = UnifiedDiscovery(config)
    return discovery.find_models()


def discover_profilers(search_paths: Optional[List[str]] = None) -> List[ProfilerInfo]:
    """Quick function to discover profilers with minimal configuration."""
    config = DiscoveryConfig(profiler_search_paths=search_paths)
    discovery = UnifiedDiscovery(config)
    return discovery.find_profilers()


# Note: Threading support can be added as future enhancement if needed
# Current implementation focuses on simplicity and reliability
