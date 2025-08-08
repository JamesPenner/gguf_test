"""
utils.py - Common Utility Functions

Part of the GGUF Framework project.
Implements common utility functions following the tiered profiling and preset-driven architecture.

Key Features:
- File system operations with robust error handling
- JSON validation and processing utilities
- File hashing and integrity checking
- Time formatting and performance measurement
- Directory management and path utilities
- String processing and text cleaning utilities

Integration:
- Used by all framework components for common operations
- Provides consistent error handling patterns
- Supports configuration validation and file management

Author: GGUF Framework Project
Version: 1.0.0
"""

import logging
import hashlib
import json
import time
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import wraps

logger = logging.getLogger(__name__)

import sys
sys.path.insert(0, "O:/SPPE/Analytics/Scripts")
import setup_paths



# Project imports (adjust based on file location)
try:
    from llm.gguf.gguf_types import GGUFResponse, ModelInfo, ProfilerResult
    from llm.gguf.exceptions import GGUFError, handle_error, ErrorStrategy
except ImportError:
    # For testing - define minimal classes if imports fail
    class GGUFResponse: pass
    class ModelInfo: pass
    class ProfilerResult: pass
    class GGUFError(Exception): pass
    class ErrorStrategy:
        STRICT = "strict"
        GRACEFUL = "graceful" 
        SILENT = "silent"
    
    def handle_error(error_strategy, exception, default_return=None, context=""):
        if error_strategy == ErrorStrategy.STRICT:
            raise exception
        elif error_strategy == ErrorStrategy.GRACEFUL:
            logger.error(f"Error in {context}: {exception}")
            return default_return
        elif error_strategy == ErrorStrategy.SILENT:
            logger.debug(f"Silenced error in {context}: {exception}")
            return default_return
        else:
            raise exception

logger = logging.getLogger(__name__)


# File System Utilities
def ensure_directory_exists(directory_path: Union[str, Path], 
                          error_strategy: ErrorStrategy = ErrorStrategy.GRACEFUL) -> bool:
    """
    Ensure a directory exists, creating it if necessary.
    
    Args:
        directory_path: Path to the directory
        error_strategy: How to handle errors
        
    Returns:
        bool: True if directory exists or was created successfully
        
    Example:
        >>> ensure_directory_exists("/path/to/models")
        True
        >>> ensure_directory_exists("/invalid/path", ErrorStrategy.STRICT)
        # Raises exception if fails
    """
    try:
        path = Path(directory_path)
        path.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Directory ensured: {path}")
        return True
    except Exception as e:
        return handle_error(
            error_strategy,
            e,
            default_return=False,
            context=f"ensure_directory_exists({directory_path})"
        )


def validate_file_exists(file_path: Union[str, Path], 
                        error_strategy: ErrorStrategy = ErrorStrategy.GRACEFUL) -> bool:
    """
    Validate that a file exists and is readable.
    
    Args:
        file_path: Path to the file
        error_strategy: How to handle errors
        
    Returns:
        bool: True if file exists and is readable
        
    Example:
        >>> validate_file_exists("config.json")
        True
        >>> validate_file_exists("missing.json")
        False
    """
    try:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if not path.is_file():
            raise ValueError(f"Path is not a file: {path}")
        if not os.access(path, os.R_OK):
            raise PermissionError(f"File not readable: {path}")
        return True
    except Exception as e:
        return handle_error(
            error_strategy,
            e,
            default_return=False,
            context=f"validate_file_exists({file_path})"
        )


def safe_file_operation(operation: Callable, 
                       file_path: Union[str, Path],
                       error_strategy: ErrorStrategy = ErrorStrategy.GRACEFUL,
                       backup: bool = False) -> Any:
    """
    Safely perform file operations with optional backup.
    
    Args:
        operation: Function to perform on the file
        file_path: Path to the file
        error_strategy: How to handle errors
        backup: Whether to create a backup before operation
        
    Returns:
        Result of the operation or None on error
        
    Example:
        >>> def read_json(path):
        ...     with open(path, 'r') as f:
        ...         return json.load(f)
        >>> data = safe_file_operation(read_json, "config.json")
    """
    try:
        path = Path(file_path)
        backup_path = None
        
        if backup and path.exists():
            backup_path = path.with_suffix(f"{path.suffix}.backup")
            shutil.copy2(path, backup_path)
            logger.debug(f"Created backup: {backup_path}")
        
        result = operation(path)
        
        # Clean up backup on success if it was created
        if backup_path and backup_path.exists():
            backup_path.unlink()
            logger.debug(f"Removed backup: {backup_path}")
        
        return result
        
    except Exception as e:
        return handle_error(
            error_strategy,
            e,
            default_return=None,
            context=f"safe_file_operation({file_path})"
        )


# JSON Utilities
def validate_json_file(file_path: Union[str, Path], 
                      schema: Optional[Dict[str, Any]] = None,
                      error_strategy: ErrorStrategy = ErrorStrategy.GRACEFUL) -> Optional[Dict[str, Any]]:
    """
    Validate and load JSON file with optional schema validation.
    
    Args:
        file_path: Path to the JSON file
        schema: Optional schema for validation
        error_strategy: How to handle errors
        
    Returns:
        Dict containing JSON data or None on error
        
    Example:
        >>> schema = {"type": "object", "required": ["name", "version"]}
        >>> data = validate_json_file("config.json", schema)
        >>> if data:
        ...     print(f"Config version: {data['version']}")
    """
    try:
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"JSON file not found: {path}")
        
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if schema:
            validate_json_schema(data, schema)
        
        logger.debug(f"Successfully validated JSON file: {path}")
        return data
        
    except Exception as e:
        return handle_error(
            error_strategy,
            e,
            default_return=None,
            context=f"validate_json_file({file_path})"
        )


def validate_json_schema(data: Any, schema: Dict[str, Any]) -> bool:
    """
    Simple JSON schema validation for basic types and required fields.
    
    Args:
        data: Data to validate
        schema: Schema definition
        
    Returns:
        bool: True if valid
        
    Raises:
        ValueError: If validation fails
        
    Example:
        >>> schema = {"type": "object", "required": ["name"]}
        >>> validate_json_schema({"name": "test"}, schema)
        True
    """
    if "type" in schema:
        expected_type = schema["type"]
        
        type_mapping = {
            "object": dict,
            "array": list,
            "string": str,
            "number": (int, float),
            "integer": int,
            "boolean": bool,
            "null": type(None)
        }
        
        if expected_type in type_mapping:
            expected_python_type = type_mapping[expected_type]
            if not isinstance(data, expected_python_type):
                raise ValueError(f"Expected {expected_type}, got {type(data).__name__}")
    
    if schema.get("type") == "object" and isinstance(data, dict):
        required_fields = schema.get("required", [])
        for field in required_fields:
            if field not in data:
                raise ValueError(f"Required field missing: {field}")
        
        # Validate properties if specified
        if "properties" in schema:
            for prop_name, prop_schema in schema["properties"].items():
                if prop_name in data:
                    validate_json_schema(data[prop_name], prop_schema)
    
    return True


def safe_json_dump(data: Any, 
                  file_path: Union[str, Path],
                  indent: int = 2,
                  ensure_ascii: bool = False,
                  error_strategy: ErrorStrategy = ErrorStrategy.GRACEFUL) -> bool:
    """
    Safely write data to JSON file with error handling.
    
    Args:
        data: Data to write
        file_path: Path to write to
        indent: JSON indentation
        ensure_ascii: Whether to ensure ASCII encoding
        error_strategy: How to handle errors
        
    Returns:
        bool: True if successful
        
    Example:
        >>> data = {"models": ["model1", "model2"]}
        >>> safe_json_dump(data, "models.json")
        True
    """
    try:
        path = Path(file_path)
        ensure_directory_exists(path.parent, error_strategy)
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=indent, ensure_ascii=ensure_ascii, default=str)
        
        logger.debug(f"Successfully wrote JSON to: {path}")
        return True
        
    except Exception as e:
        return handle_error(
            error_strategy,
            e,
            default_return=False,
            context=f"safe_json_dump({file_path})"
        )


# File Hashing and Integrity
def calculate_file_hash(file_path: Union[str, Path], 
                       algorithm: str = "sha256",
                       chunk_size: int = 8192) -> Optional[str]:
    """
    Calculate hash of a file for integrity checking.
    
    Args:
        file_path: Path to the file
        algorithm: Hash algorithm to use
        chunk_size: Size of chunks to read
        
    Returns:
        str: Hex digest of the hash or None on error
        
    Example:
        >>> hash_value = calculate_file_hash("model.gguf")
        >>> print(f"Model hash: {hash_value}")
    """
    try:
        path = Path(file_path)
        
        if not path.exists():
            logger.error(f"File not found for hashing: {path}")
            return None
        
        hash_obj = hashlib.new(algorithm)
        
        with open(path, 'rb') as f:
            while chunk := f.read(chunk_size):
                hash_obj.update(chunk)
        
        result = hash_obj.hexdigest()
        logger.debug(f"Calculated {algorithm} hash for {path}: {result[:16]}...")
        return result
        
    except Exception as e:
        logger.error(f"Error calculating hash for {file_path}: {e}")
        return None


def verify_file_integrity(file_path: Union[str, Path], 
                         expected_hash: str,
                         algorithm: str = "sha256") -> bool:
    """
    Verify file integrity using hash comparison.
    
    Args:
        file_path: Path to the file
        expected_hash: Expected hash value
        algorithm: Hash algorithm to use
        
    Returns:
        bool: True if hashes match
        
    Example:
        >>> is_valid = verify_file_integrity("model.gguf", expected_hash)
        >>> if not is_valid:
        ...     print("File may be corrupted")
    """
    try:
        actual_hash = calculate_file_hash(file_path, algorithm)
        if actual_hash is None:
            return False
        
        matches = actual_hash.lower() == expected_hash.lower()
        
        if matches:
            logger.debug(f"File integrity verified: {file_path}")
        else:
            logger.warning(f"File integrity check failed: {file_path}")
            logger.warning(f"Expected: {expected_hash}")
            logger.warning(f"Actual: {actual_hash}")
        
        return matches
        
    except Exception as e:
        logger.error(f"Error verifying file integrity: {e}")
        return False


# Time and Performance Utilities
def format_execution_time(seconds: float, precision: int = 3) -> str:
    """
    Format execution time in human-readable format.
    
    Args:
        seconds: Time in seconds
        precision: Decimal precision
        
    Returns:
        str: Formatted time string
        
    Example:
        >>> format_execution_time(65.123)
        '1m 5.123s'
        >>> format_execution_time(0.0045)
        '4.500ms'
    """
    if seconds < 0.001:
        return f"{seconds * 1_000_000:.{precision}f}μs"
    elif seconds < 1:
        return f"{seconds * 1000:.{precision}f}ms"
    elif seconds < 60:
        return f"{seconds:.{precision}f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        remaining_seconds = seconds % 60
        return f"{minutes}m {remaining_seconds:.{precision}f}s"
    else:
        hours = int(seconds // 3600)
        remaining_minutes = int((seconds % 3600) // 60)
        remaining_seconds = seconds % 60
        return f"{hours}h {remaining_minutes}m {remaining_seconds:.{precision}f}s"


def time_function(func: Callable) -> Callable:
    """
    Decorator to measure function execution time.
    
    Args:
        func: Function to time
        
    Returns:
        Wrapped function that logs execution time
        
    Example:
        >>> @time_function
        ... def slow_operation():
        ...     time.sleep(1)
        >>> slow_operation()  # Logs execution time
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            execution_time = time.time() - start_time
            logger.info(f"{func.__name__} completed in {format_execution_time(execution_time)}")
            return result
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"{func.__name__} failed after {format_execution_time(execution_time)}: {e}")
            raise
    return wrapper


class PerformanceTimer:
    """
    Context manager for timing operations.
    
    Example:
        >>> with PerformanceTimer("model_loading") as timer:
        ...     # Load model
        ...     pass
        >>> print(f"Elapsed: {timer.elapsed}")
    """
    
    def __init__(self, operation_name: str, log_result: bool = True):
        self.operation_name = operation_name
        self.log_result = log_result
        self.start_time = 0
        self.end_time = 0
        self.elapsed = 0
    
    def __enter__(self):
        self.start_time = time.time()
        logger.debug(f"Starting timer for: {self.operation_name}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.time()
        self.elapsed = self.end_time - self.start_time
        
        if self.log_result:
            if exc_type is None:
                logger.info(f"{self.operation_name} completed in {format_execution_time(self.elapsed)}")
            else:
                logger.error(f"{self.operation_name} failed after {format_execution_time(self.elapsed)}")


# String and Text Utilities
def clean_string(text: str, 
                preserve_newlines: bool = False,
                remove_extra_spaces: bool = True) -> str:
    """
    Clean and normalize string content.
    
    Args:
        text: Text to clean
        preserve_newlines: Whether to keep newline characters
        remove_extra_spaces: Whether to collapse multiple spaces
        
    Returns:
        str: Cleaned text
        
    Example:
        >>> clean_string("  Hello    world  \\n\\n  ")
        'Hello world'
        >>> clean_string("  Hello\\nworld  ", preserve_newlines=True)
        'Hello\\nworld'
    """
    if not isinstance(text, str):
        return str(text)
    
    # Remove or normalize whitespace
    if not preserve_newlines:
        text = re.sub(r'\s+', ' ', text)
    elif remove_extra_spaces:
        # Keep newlines but remove extra spaces - be more aggressive with space removal
        lines = text.split('\n')
        cleaned_lines = []
        for line in lines:
            # Clean each line individually
            cleaned_line = re.sub(r'[ \t]+', ' ', line.strip())
            cleaned_lines.append(cleaned_line)
        text = '\n'.join(cleaned_lines)
        # Remove empty lines that result from cleaning
        text = re.sub(r'\n\s*\n', '\n\n', text)
    
    return text.strip()


def extract_json_from_text(text: str) -> Optional[Dict[str, Any]]:
    """
    Extract JSON objects from text content.
    
    Args:
        text: Text that may contain JSON
        
    Returns:
        Dict: First valid JSON object found or None
        
    Example:
        >>> text = "Here's the data: {'name': 'test'} and more text"
        >>> result = extract_json_from_text(text)
        >>> print(result)  # {'name': 'test'}
    """
    try:
        # Try parsing the entire text first
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # Look for JSON-like patterns
    json_patterns = [
        r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}',  # Nested objects
        r'\{[^}]+\}',                         # Simple objects
        r'\[[^\]]+\]'                         # Arrays
    ]
    
    for pattern in json_patterns:
        matches = re.findall(pattern, text, re.DOTALL)
        for match in matches:
            try:
                # Try to fix common issues
                fixed_match = match.replace("'", '"')  # Single to double quotes
                return json.loads(fixed_match)
            except json.JSONDecodeError:
                continue
    
    return None


def sanitize_filename(filename: str, replacement: str = "_") -> str:
    """
    Sanitize filename for cross-platform compatibility.
    
    Args:
        filename: Original filename
        replacement: Character to replace invalid characters
        
    Returns:
        str: Sanitized filename
        
    Example:
        >>> sanitize_filename("model<name>.gguf")
        'model_name_.gguf'
    """
    # Remove or replace invalid characters
    invalid_chars = r'[<>:"/\\|?*\x00-\x1f]'
    sanitized = re.sub(invalid_chars, replacement, filename)
    
    # Remove trailing periods and spaces (Windows compatibility)
    sanitized = sanitized.rstrip('. ')
    
    # Ensure not empty
    if not sanitized:
        sanitized = "unnamed_file"
    
    # Limit length (most filesystems support 255 chars)
    if len(sanitized) > 255:
        name, ext = os.path.splitext(sanitized)
        max_name_length = 255 - len(ext)
        sanitized = name[:max_name_length] + ext
    
    return sanitized


# System and Environment Utilities
def get_system_info() -> Dict[str, Any]:
    """
    Get basic system information for debugging.
    
    Returns:
        Dict: System information
        
    Example:
        >>> info = get_system_info()
        >>> print(f"Python version: {info['python_version']}")
    """
    import platform
    
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "working_directory": os.getcwd(),
        "script_path": sys.argv[0] if sys.argv else "unknown"
    }


def get_file_size_mb(file_path: Union[str, Path]) -> float:
    """
    Get file size in megabytes.
    
    Args:
        file_path: Path to the file
        
    Returns:
        float: File size in MB or 0 if file doesn't exist
        
    Example:
        >>> size = get_file_size_mb("large_model.gguf")
        >>> print(f"Model size: {size:.1f} MB")
    """
    try:
        path = Path(file_path)
        if path.exists() and path.is_file():
            return path.stat().st_size / (1024 * 1024)
        return 0.0
    except Exception as e:
        logger.debug(f"Error getting file size for {file_path}: {e}")
        return 0.0


def parallel_process(items: List[Any], 
                   process_func: Callable,
                   max_workers: int = 4,
                   timeout: Optional[float] = None) -> List[Any]:
    """
    Process items in parallel using ThreadPoolExecutor.
    
    Args:
        items: List of items to process
        process_func: Function to apply to each item
        max_workers: Maximum number of worker threads
        timeout: Timeout for each operation
        
    Returns:
        List: Results from processing (None for failed items)
        
    Example:
        >>> def process_file(filepath):
        ...     return calculate_file_hash(filepath)
        >>> files = ["file1.txt", "file2.txt"]
        >>> hashes = parallel_process(files, process_file)
    """
    results = [None] * len(items)
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_index = {
            executor.submit(process_func, item): i 
            for i, item in enumerate(items)
        }
        
        # Collect results
        for future in as_completed(future_to_index, timeout=timeout):
            index = future_to_index[future]
            try:
                results[index] = future.result(timeout=timeout)
            except Exception as e:
                logger.warning(f"Failed to process item {index}: {e}")
                results[index] = None
    
    return results


# Configuration Utilities
def merge_configs(base_config: Dict[str, Any], 
                 override_config: Dict[str, Any],
                 deep_merge: bool = True) -> Dict[str, Any]:
    """
    Merge configuration dictionaries.
    
    Args:
        base_config: Base configuration
        override_config: Configuration to merge in
        deep_merge: Whether to deep merge nested dictionaries
        
    Returns:
        Dict: Merged configuration
        
    Example:
        >>> base = {"models": {"timeout": 30}, "debug": False}
        >>> override = {"models": {"max_size": 1000}, "debug": True}
        >>> merged = merge_configs(base, override)
        >>> # Result: {"models": {"timeout": 30, "max_size": 1000}, "debug": True}
    """
    if not deep_merge:
        result = base_config.copy()
        result.update(override_config)
        return result
    
    result = base_config.copy()
    
    for key, value in override_config.items():
        if (key in result and 
            isinstance(result[key], dict) and 
            isinstance(value, dict)):
            result[key] = merge_configs(result[key], value, deep_merge=True)
        else:
            result[key] = value
    
    return result


def validate_config_structure(config: Dict[str, Any], 
                            required_keys: List[str],
                            optional_keys: Optional[List[str]] = None) -> Tuple[bool, List[str]]:
    """
    Validate configuration structure.
    
    Args:
        config: Configuration to validate
        required_keys: Keys that must be present
        optional_keys: Keys that are allowed but not required
        
    Returns:
        Tuple: (is_valid, list_of_errors)
        
    Example:
        >>> config = {"name": "test", "version": "1.0"}
        >>> valid, errors = validate_config_structure(config, ["name", "version"])
        >>> print(f"Valid: {valid}, Errors: {errors}")
    """
    errors = []
    
    # Check required keys
    for key in required_keys:
        if key not in config:
            errors.append(f"Missing required key: {key}")
    
    # Check for unexpected keys
    if optional_keys is not None:
        allowed_keys = set(required_keys + optional_keys)
        for key in config.keys():
            if key not in allowed_keys:
                errors.append(f"Unexpected key: {key}")
    
    return len(errors) == 0, errors