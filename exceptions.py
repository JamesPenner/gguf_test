"""
exceptions.py - Comprehensive Exception System for GGUF Framework

Part of the GGUF Framework project.
Implements comprehensive exception handling following the tiered profiling and preset-driven architecture.

Key Features:
- GGUF-specific exception hierarchy with detailed context
- Hardware-aware error handling and optimization suggestions
- llama-cpp-python error mapping and translation
- Error strategy implementation with graceful degradation
- Contextual recovery suggestions for all error types

Author: GGUF Framework Project
Version: 1.1.0 (Cleaned - removed unnecessary shared module dependency)
"""

import logging
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field
from pathlib import Path
import json
import time
from datetime import datetime
from enum import Enum
import sys
import traceback

logger = logging.getLogger(__name__)


class ErrorStrategy(Enum):
    """Error handling strategies for different deployment scenarios."""
    STRICT = "strict"      # Raise all exceptions
    GRACEFUL = "graceful"  # Log errors, return defaults
    SILENT = "silent"      # Silent fallback


class LLMError(Exception):
    """Base exception for all LLM framework errors."""
    
    def __init__(self, message: str, recovery_suggestion: Optional[str] = None,
                 fallback_available: bool = False, error_code: Optional[str] = None,
                 error_strategy: ErrorStrategy = ErrorStrategy.GRACEFUL):
        super().__init__(message)
        self.message = message
        self.recovery_suggestion = recovery_suggestion or "Try again or check configuration"
        self.fallback_available = fallback_available
        self.error_code = error_code or "UNKNOWN_ERROR"
        self.error_strategy = error_strategy
        self.context: Dict[str, Any] = {}
        self.original_exception: Optional[Exception] = None
    
    def add_context(self, **kwargs):
        """Add contextual information to the error."""
        self.context.update(kwargs)
        return self
    
    def set_original_exception(self, exception: Exception):
        """Set the original exception that caused this error."""
        self.original_exception = exception
        return self
    
    def get_help_message(self) -> str:
        """Get formatted help message with recovery suggestions."""
        help_msg = f"Error: {self.message}\nError Code: {self.error_code}"
        if self.recovery_suggestion:
            help_msg += f"\n\nSuggested fix: {self.recovery_suggestion}"
        if self.fallback_available:
            help_msg += f"\n\nA fallback option is available.\nThe framework will attempt automatic recovery."
        if self.context:
            help_msg += f"\nContext: {self.context}"
        if self.original_exception:
            help_msg += f"\nOriginal error: {self.original_exception}"
        return help_msg
    
    def should_continue(self) -> bool:
        """Determine if execution should continue after this error."""
        return self.error_strategy in (ErrorStrategy.GRACEFUL, ErrorStrategy.SILENT)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert error to dictionary for serialization."""
        return {
            "type": self.__class__.__name__,
            "message": self.message,
            "error_code": self.error_code,
            "recovery_suggestion": self.recovery_suggestion,
            "fallback_available": self.fallback_available,
            "error_strategy": self.error_strategy.value,
            "context": self.context,
            "original_exception": str(self.original_exception) if self.original_exception else None
        }


# Base error types
class ModelError(LLMError):
    """Model-related errors."""
    
    def __init__(self, message: str, model_path: Optional[str] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = "Check model path, file permissions, and available memory"
        if 'fallback_available' not in kwargs:
            kwargs['fallback_available'] = True
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "MODEL_ERROR"
        super().__init__(message, **kwargs)
        if model_path:
            self.add_context(model_path=model_path)


class GenerationError(LLMError):
    """Text generation errors."""
    
    def __init__(self, message: str, prompt: Optional[str] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = "Try reducing max_tokens, adjusting temperature, or using a simpler prompt"
        if 'fallback_available' not in kwargs:
            kwargs['fallback_available'] = True
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "GENERATION_FAILED"
        super().__init__(message, **kwargs)
        if prompt:
            self.add_context(prompt_length=len(prompt))


class ConfigurationError(LLMError):
    """Configuration-related errors."""
    
    def __init__(self, message: str, config_key: Optional[str] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = "Check configuration values or use fallback defaults"
        if 'fallback_available' not in kwargs:
            kwargs['fallback_available'] = True
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "CONFIG_ERROR"
        super().__init__(message, **kwargs)
        if config_key:
            self.add_context(config_key=config_key)


class ResourceError(LLMError):
    """Resource-related errors (memory, disk, etc.)."""
    
    def __init__(self, message: str, resource_type: Optional[str] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = "Free up system resources or reduce resource usage"
        if 'fallback_available' not in kwargs:
            kwargs['fallback_available'] = True
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "RESOURCE_ERROR"
        super().__init__(message, **kwargs)
        if resource_type:
            self.add_context(resource_type=resource_type)


class ValidationError(LLMError):
    """Input validation errors."""
    
    def __init__(self, message: str, field_name: Optional[str] = None, 
                 expected_type: Optional[str] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = "Check input format and types"
        if 'fallback_available' not in kwargs:
            kwargs['fallback_available'] = True
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "VALIDATION_FAILED"
        super().__init__(message, **kwargs)
        if field_name:
            self.add_context(field_name=field_name)
        if expected_type:
            self.add_context(expected_type=expected_type)


class NetworkError(LLMError):
    """Network-related errors."""
    
    def __init__(self, message: str, endpoint: Optional[str] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = "Check network connection and service availability"
        if 'fallback_available' not in kwargs:
            kwargs['fallback_available'] = True
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "NETWORK_ERROR"
        super().__init__(message, **kwargs)
        if endpoint:
            self.add_context(endpoint=endpoint)


class ToolExecutionError(LLMError):
    """Tool execution errors."""
    
    def __init__(self, message: str, tool_name: Optional[str] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = "Check tool requirements or continue without tools"
        if 'fallback_available' not in kwargs:
            kwargs['fallback_available'] = True
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "TOOL_FAILED"
        super().__init__(message, **kwargs)
        if tool_name:
            self.add_context(tool_name=tool_name)


class RAGError(LLMError):
    """Retrieval Augmented Generation errors."""
    
    def __init__(self, message: str, rag_source: Optional[str] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = "Try manual context or continue without RAG"
        if 'fallback_available' not in kwargs:
            kwargs['fallback_available'] = True
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "RAG_FAILED"
        super().__init__(message, **kwargs)
        if rag_source:
            self.add_context(rag_source=rag_source)


class ContextError(LLMError):
    """Context handling errors."""
    
    def __init__(self, message: str, context_length: Optional[int] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = "Reduce context length or use context chunking"
        if 'fallback_available' not in kwargs:
            kwargs['fallback_available'] = True
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "CONTEXT_ERROR"
        super().__init__(message, **kwargs)
        if context_length:
            self.add_context(context_length=context_length)


# GGUF-specific exception classes

class GGUFError(LLMError):
    """Base GGUF exception class with enhanced context and optimization suggestions."""
    
    def __init__(self, message: str, **kwargs):
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "GGUF_ERROR"
        super().__init__(message, **kwargs)


class GGUFModelLoadError(ModelError):
    """GGUF model loading failed - provides specific guidance for GGUF model issues."""
    
    def __init__(self, message: str, model_path: Optional[str] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = "Check model file exists, has correct permissions, and sufficient RAM/VRAM"
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "GGUF_MODEL_LOAD_FAILED"
        super().__init__(message, model_path=model_path, **kwargs)


class GGUFModelNotFoundError(GGUFModelLoadError):
    """GGUF model file not found."""
    
    def __init__(self, model_path: str, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = f"Verify model path exists: {model_path}. Check file permissions and download if missing"
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "GGUF_MODEL_NOT_FOUND"
        super().__init__(f"GGUF model not found: {model_path}", model_path=model_path, **kwargs)


class GGUFModelInvalidError(GGUFModelLoadError):
    """GGUF model file is invalid or corrupted."""
    
    def __init__(self, message: str, model_path: Optional[str] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = "Re-download model file or verify file integrity. Check GGUF format compatibility"
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "GGUF_MODEL_INVALID"
        super().__init__(message, model_path=model_path, **kwargs)


class GGUFGenerationError(GenerationError):
    """GGUF text generation failed."""
    
    def __init__(self, message: str, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = "Try shorter prompt, reduce max_tokens, or adjust generation parameters"
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "GGUF_GENERATION_FAILED"
        super().__init__(message, **kwargs)


class GGUFContextError(ContextError):
    """GGUF context length exceeded or context handling failed."""
    
    def __init__(self, message: str, context_length: Optional[int] = None, 
                 max_context: Optional[int] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            if max_context:
                kwargs['recovery_suggestion'] = f"Reduce input to under {max_context} tokens or increase n_ctx parameter"
            else:
                kwargs['recovery_suggestion'] = "Reduce input length or increase n_ctx in model configuration"
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "GGUF_CONTEXT_EXCEEDED"
        super().__init__(message, context_length=context_length, **kwargs)
        if max_context:
            self.add_context(max_context=max_context)


class GGUFMemoryError(ResourceError):
    """GGUF memory allocation failed."""
    
    def __init__(self, message: str, required_memory_mb: Optional[float] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = "Free system memory, reduce model layers on GPU, or use smaller quantization"
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "GGUF_MEMORY_ERROR"
        super().__init__(message, resource_type="memory", **kwargs)
        if required_memory_mb:
            self.add_context(required_memory_mb=required_memory_mb)


class GGUFHardwareError(ResourceError):
    """GGUF hardware-specific error (GPU/CPU)."""
    
    def __init__(self, message: str, hardware_type: Optional[str] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            if hardware_type == "gpu":
                kwargs['recovery_suggestion'] = "Check GPU drivers, CUDA installation, or fall back to CPU"
            elif hardware_type == "cpu":
                kwargs['recovery_suggestion'] = "Reduce thread count or model complexity"
            else:
                kwargs['recovery_suggestion'] = "Check hardware compatibility and drivers"
        if 'error_code' not in kwargs:
            kwargs['error_code'] = f"GGUF_HARDWARE_ERROR_{hardware_type.upper()}" if hardware_type else "GGUF_HARDWARE_ERROR"
        super().__init__(message, resource_type=hardware_type or "hardware", **kwargs)
        
        if hardware_type:
            self.add_context(hardware_type=hardware_type)


class GGUFConfigurationError(ConfigurationError):
    """GGUF configuration parameter error."""
    
    def __init__(self, message: str, config_key: Optional[str] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            if config_key:
                kwargs['recovery_suggestion'] = f"Check {config_key} parameter value or use auto-configuration"
            else:
                kwargs['recovery_suggestion'] = "Verify all GGUF configuration parameters and use recommended defaults"
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "GGUF_CONFIG_ERROR"
        super().__init__(message, config_key=config_key, **kwargs)


class GGUFLibraryError(LLMError):
    """GGUF library or dependency error."""
    
    def __init__(self, message: str, library_name: Optional[str] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = "Install or update llama-cpp-python and dependencies"
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "GGUF_LIBRARY_ERROR"
        if 'fallback_available' not in kwargs:
            kwargs['fallback_available'] = False
        super().__init__(message, **kwargs)
        if library_name:
            self.add_context(library_name=library_name)


class GGUFQuantizationError(GGUFError):
    """GGUF quantization-related error."""
    
    def __init__(self, message: str, quantization_type: Optional[str] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = "Try different quantization level or use non-quantized model"
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "GGUF_QUANTIZATION_ERROR"
        super().__init__(message, **kwargs)
        if quantization_type:
            self.add_context(quantization_type=quantization_type)


class GGUFStreamingError(GGUFGenerationError):
    """GGUF streaming generation error."""
    
    def __init__(self, message: str, chunk_index: Optional[int] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = "Use non-streaming generation or check network stability"
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "GGUF_STREAMING_ERROR"
        super().__init__(message, **kwargs)
        if chunk_index is not None:
            self.add_context(chunk_index=chunk_index)


class GGUFTokenizationError(GGUFError):
    """GGUF tokenization error."""
    
    def __init__(self, message: str, text_length: Optional[int] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = "Check input text encoding or use different tokenizer"
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "GGUF_TOKENIZATION_ERROR"
        super().__init__(message, **kwargs)
        if text_length:
            self.add_context(text_length=text_length)


class GGUFNetworkError(NetworkError):
    """GGUF network-related error."""
    
    def __init__(self, message: str, endpoint: Optional[str] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = "Check network connection or use local model"
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "GGUF_NETWORK_ERROR"
        super().__init__(message, endpoint=endpoint, **kwargs)


class GGUFRAGError(RAGError):
    """GGUF RAG (Retrieval Augmented Generation) error."""
    
    def __init__(self, message: str, rag_source: Optional[str] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = "Continue without RAG or check vector store availability"
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "GGUF_RAG_ERROR"
        super().__init__(message, rag_source=rag_source, **kwargs)


class GGUFToolError(ToolExecutionError):
    """GGUF tool execution error."""
    
    def __init__(self, message: str, tool_name: Optional[str] = None, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = "Continue without tools or check tool availability"
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "GGUF_TOOL_ERROR"
        super().__init__(message, tool_name=tool_name, **kwargs)

class GGUFProfilerError(GGUFError):
    """GGUF model profiling failed."""
    
    def __init__(self, message: str, **kwargs):
        if 'recovery_suggestion' not in kwargs:
            kwargs['recovery_suggestion'] = "Check profiler configuration, model compatibility, or try with different profiler"
        if 'error_code' not in kwargs:
            kwargs['error_code'] = "GGUF_PROFILER_FAILED"
        super().__init__(message, **kwargs)


# Error handling utilities

def create_error_from_exception(exc: Exception, error_strategy: ErrorStrategy = ErrorStrategy.GRACEFUL,
                               recovery_suggestion: Optional[str] = None) -> LLMError:
    """Create an appropriate LLMError from a generic exception."""
    error_msg = str(exc)
    error = LLMError(
        error_msg,
        recovery_suggestion=recovery_suggestion or "Check the error details and try again",
        fallback_available=True,
        error_code="UNKNOWN_ERROR",
        error_strategy=error_strategy
    )
    error.set_original_exception(exc)
    return error


def handle_error_strategy(error: LLMError, error_strategy: ErrorStrategy, 
                         fallback_value: Any = None) -> Any:
    """Handle an error according to the specified strategy."""
    if error_strategy == ErrorStrategy.STRICT:
        raise error
    elif error_strategy == ErrorStrategy.GRACEFUL:
        logger.error(f"Graceful error handling: {error.get_help_message()}")
        return fallback_value
    elif error_strategy == ErrorStrategy.SILENT:
        logger.debug(f"Silent error handling: {error.message}")
        return fallback_value
    else:
        logger.warning(f"Unknown error strategy {error_strategy}, defaulting to graceful")
        logger.error(f"Graceful error handling: {error.get_help_message()}")
        return fallback_value


def handle_error(error_strategy: ErrorStrategy, 
                exception: Exception, 
                default_return: Any = None,
                context: str = "") -> Any:
    """
    Standard error handling for GGUF Framework.
    
    Args:
        error_strategy: How to handle the error
        exception: The exception to handle
        default_return: Value to return for graceful/silent strategies
        context: Additional context for logging
    
    Returns:
        default_return for graceful/silent strategies, raises for strict
    """
    logger.debug(f"Handling error in {context}: {exception}")
    
    if error_strategy == ErrorStrategy.STRICT:
        logger.error(f"Strict mode - raising error in {context}: {exception}")
        raise exception
    elif error_strategy == ErrorStrategy.GRACEFUL:
        logger.error(f"Graceful error handling in {context}: {exception}")
        return default_return
    elif error_strategy == ErrorStrategy.SILENT:
        logger.debug(f"Silent error handling in {context}: {exception}")
        return default_return
    else:
        logger.warning(f"Unknown error strategy {error_strategy}, defaulting to graceful in {context}")
        logger.error(f"Error in {context}: {exception}")
        return default_return


def create_gguf_error_from_llama_cpp_exception(
    exception: Exception,
    context: Optional[Dict[str, Any]] = None
) -> GGUFError:
    """
    Convert llama-cpp-python exceptions to appropriate GGUF exceptions.
    
    Args:
        exception: Original llama-cpp exception
        context: Additional context information
        
    Returns:
        Appropriate GGUF exception with context
    """
    error_msg = str(exception).lower()
    context = context or {}
    
    logger.debug(f"Converting llama-cpp exception to GGUF error: {exception}")
    
    # Memory errors (check first as they're critical)
    if any(keyword in error_msg for keyword in ["memory", "allocation", "malloc", "out of memory", "oom"]):
        return GGUFMemoryError(
            f"Memory error in llama-cpp: {str(exception)}"
        ).add_context(**context)
    
    # Hardware errors
    elif any(keyword in error_msg for keyword in ["cuda", "gpu", "opencl", "metal"]):
        return GGUFHardwareError(
            f"GPU error in llama-cpp: {str(exception)}",
            hardware_type="gpu"
        ).add_context(**context)
    
    elif any(keyword in error_msg for keyword in ["cpu", "thread", "avx"]):
        return GGUFHardwareError(
            f"CPU error in llama-cpp: {str(exception)}",
            hardware_type="cpu"
        ).add_context(**context)
    
    # Context errors
    elif any(keyword in error_msg for keyword in ["context", "ctx", "sequence", "kv cache"]):
        return GGUFContextError(
            f"Context error in llama-cpp: {str(exception)}"
        ).add_context(**context)
    
    # File/Path errors
    elif any(keyword in error_msg for keyword in ["file", "path", "not found", "open", "does not exist", "no such file"]):
        model_path = context.get('model_path', 'unknown')
        if any(pattern in error_msg for pattern in ["not found", "does not exist", "no such file"]):
            return GGUFModelNotFoundError(model_path).add_context(**context)
        else:
            return GGUFModelInvalidError(
                f"File error in llama-cpp: {str(exception)}",
                model_path=model_path
            ).add_context(**context)
    
    # Streaming errors
    elif any(keyword in error_msg for keyword in ["stream", "chunk"]):
        return GGUFStreamingError(
            f"Streaming error in llama-cpp: {str(exception)}",
            chunk_index=context.get('chunk_index')
        ).add_context(**context)
    
    # Tokenization errors
    elif any(keyword in error_msg for keyword in ["token", "vocab", "encoding", "encode", "decode"]):
        return GGUFTokenizationError(
            f"Tokenization error in llama-cpp: {str(exception)}",
            text_length=context.get('text_length')
        ).add_context(**context)
    
    # Network errors
    elif any(keyword in error_msg for keyword in ["network", "connection", "timeout"]):
        return GGUFNetworkError(
            f"Network error in llama-cpp: {str(exception)}",
            endpoint=context.get('endpoint')
        ).add_context(**context)
    
    # Invalid/corrupt errors
    elif any(keyword in error_msg for keyword in ["invalid", "corrupt", "format", "parse"]):
        return GGUFModelInvalidError(
            f"Invalid model in llama-cpp: {str(exception)}",
            model_path=context.get('model_path')
        ).add_context(**context)
    
    else:
        # Generic GGUF generation error for unknown llama-cpp errors
        return GGUFGenerationError(
            f"llama-cpp error: {str(exception)}"
        ).add_context(**context)


def handle_gguf_error_with_strategy(
    error: LLMError,
    error_strategy: ErrorStrategy,
    fallback_value: Any = None,
    logger_instance: Optional[logging.Logger] = None
) -> Any:
    """
    Handle GGUF error according to the specified strategy.
    
    Args:
        error: The GGUF error to handle
        error_strategy: How to handle the error
        fallback_value: Value to return for graceful/silent strategies
        logger_instance: Logger to use (defaults to module logger)
        
    Returns:
        fallback_value for graceful/silent strategies, raises for strict
    """
    log = logger_instance or logger
    
    if error_strategy == ErrorStrategy.STRICT:
        log.error(f"Strict mode - raising GGUF error: {error.get_help_message()}")
        raise error
    elif error_strategy == ErrorStrategy.GRACEFUL:
        log.error(f"Graceful GGUF error handling: {error.get_help_message()}")
        return fallback_value
    elif error_strategy == ErrorStrategy.SILENT:
        log.debug(f"Silent GGUF error handling: {error.message}")
        return fallback_value
    else:
        log.warning(f"Unknown error strategy {error_strategy}, defaulting to graceful")
        log.error(f"Graceful GGUF error handling: {error.get_help_message()}")
        return fallback_value


def suggest_gguf_optimization(error: GGUFError) -> Optional[str]:
    """
    Suggest GGUF-specific optimizations based on error type.
    
    Args:
        error: GGUF error to analyze
        
    Returns:
        Optimization suggestion or None if no specific suggestion available
    """
    if isinstance(error, GGUFMemoryError):
        return "Try: reduce gpu_layers, use smaller quantization (Q4_K_M -> Q8_0), or increase system RAM"
    
    elif isinstance(error, GGUFHardwareError):
        hardware_type = error.context.get('hardware_type')
        if hardware_type == "gpu":
            return "Try: update GPU drivers, reduce gpu_layers to 0 for CPU fallback, or check CUDA installation"
        elif hardware_type == "cpu":
            return "Try: reduce n_threads, enable mmap=True, or use hardware-optimized build"
        else:
            return "Try: check hardware compatibility and update drivers"
    
    elif isinstance(error, GGUFContextError):
        max_context = error.context.get('max_context')
        if max_context:
            return f"Try: reduce input to under {max_context} tokens or increase n_ctx parameter"
        else:
            return "Try: reduce input length or increase n_ctx in configuration"
    
    elif isinstance(error, GGUFQuantizationError):
        return "Try: use different quantization (Q4_K_M, Q5_K_M, Q8_0) or full precision model"
    
    elif isinstance(error, GGUFModelLoadError):
        return "Try: verify model file integrity, check available memory, or use smaller model"
    
    elif isinstance(error, GGUFConfigurationError):
        config_key = error.context.get('config_key')
        if config_key == "gpu_layers":
            return "Try: reduce gpu_layers value or set to 0 for CPU-only mode"
        elif config_key == "n_ctx":
            return "Try: reduce n_ctx value or increase available memory"
        elif config_key == "n_threads":
            return "Try: reduce n_threads to number of CPU cores or lower"
        else:
            return "Try: check configuration values against model requirements"
    
    # No specific optimization for other error types
    return None


# Compatibility functions for integration
def get_error_recovery_suggestion(error: Exception) -> str:
    """Get recovery suggestion for any error type."""
    if isinstance(error, LLMError):
        return error.recovery_suggestion or "Try again or check configuration"
    else:
        return "Check the error details and try again"


def is_recoverable_error(error: Exception) -> bool:
    """Check if an error is recoverable."""
    if isinstance(error, LLMError):
        return error.fallback_available
    # Assume non-LLM errors are not recoverable by default
    return False


def get_error_context(error: Exception) -> Dict[str, Any]:
    """Get error context information."""
    if isinstance(error, LLMError):
        return error.context.copy()
    else:
        return {"original_error": str(error), "error_type": type(error).__name__}


# Error reporting and logging utilities
def log_gguf_error(error: GGUFError, 
                  context: str = "",
                  logger_instance: Optional[logging.Logger] = None) -> None:
    """
    Log GGUF error with appropriate level and context.
    
    Args:
        error: GGUF error to log
        context: Additional context for the log message
        logger_instance: Logger to use (defaults to module logger)
    """
    log = logger_instance or logger
    
    # Determine log level based on error severity
    if isinstance(error, (GGUFLibraryError, GGUFHardwareError)):
        log_level = logging.ERROR
    elif isinstance(error, (GGUFMemoryError, GGUFModelLoadError)):
        log_level = logging.ERROR
    elif isinstance(error, (GGUFConfigurationError, GGUFContextError)):
        log_level = logging.WARNING
    else:
        log_level = logging.INFO
    
    # Create detailed log message
    log_msg = f"GGUF Error in {context}: {error.get_help_message()}" if context else f"GGUF Error: {error.get_help_message()}"
    
    log.log(log_level, log_msg)
    
    # Log optimization suggestion if available
    suggestion = suggest_gguf_optimization(error)
    if suggestion:
        log.info(f"Optimization suggestion: {suggestion}")


def create_error_summary(errors: List[Exception]) -> Dict[str, Any]:
    """
    Create a summary of multiple errors for reporting.
    
    Args:
        errors: List of errors to summarize
        
    Returns:
        Error summary dictionary
    """
    summary = {
        "total_errors": len(errors),
        "error_types": {},
        "gguf_errors": 0,
        "recoverable_errors": 0,
        "critical_errors": 0,
        "optimization_suggestions": [],
        "timestamp": datetime.now().isoformat()
    }
    
    for error in errors:
        error_type = type(error).__name__
        summary["error_types"][error_type] = summary["error_types"].get(error_type, 0) + 1
        
        # Check if it's a GGUF error by checking class name or inheritance
        is_gguf_error = (
            isinstance(error, (GGUFError, GGUFModelLoadError, GGUFModelNotFoundError, GGUFModelInvalidError,
                              GGUFGenerationError, GGUFContextError, GGUFMemoryError, GGUFHardwareError, 
                              GGUFConfigurationError, GGUFLibraryError, GGUFQuantizationError,
                              GGUFStreamingError, GGUFTokenizationError, GGUFNetworkError, 
                              GGUFRAGError, GGUFToolError)) or
            error_type.startswith('GGUF') or
            (hasattr(error, 'error_code') and hasattr(error.error_code, 'startswith') and 
             error.error_code.startswith('GGUF_'))
        )
        
        if is_gguf_error:
            summary["gguf_errors"] += 1
            
            # Get optimization suggestions for GGUF errors
            suggestion = suggest_gguf_optimization(error)
            if suggestion and suggestion not in summary["optimization_suggestions"]:
                summary["optimization_suggestions"].append(suggestion)
        
        if isinstance(error, LLMError):
            if error.fallback_available:
                summary["recoverable_errors"] += 1
            
            # Consider certain errors as critical
            if isinstance(error, (GGUFLibraryError, GGUFHardwareError, GGUFMemoryError)):
                summary["critical_errors"] += 1
    
    return summary


# Exception validation and testing utilities
def validate_gguf_exception_hierarchy() -> bool:
    """
    Validate that all GGUF exceptions properly inherit from base classes.
    
    Returns:
        True if hierarchy is valid, False otherwise
    """
    try:
        # Test that all GGUF exceptions inherit from appropriate base classes
        gguf_exceptions = [
            GGUFError, GGUFModelLoadError, GGUFModelNotFoundError, GGUFModelInvalidError,
            GGUFGenerationError, GGUFContextError, GGUFMemoryError, GGUFHardwareError,
            GGUFConfigurationError, GGUFLibraryError, GGUFQuantizationError,
            GGUFStreamingError, GGUFTokenizationError, GGUFNetworkError,
            GGUFRAGError, GGUFToolError
        ]
        
        for exc_class in gguf_exceptions:
            # All should inherit from LLMError
            if not issubclass(exc_class, LLMError):
                logger.error(f"{exc_class.__name__} does not inherit from LLMError")
                return False
            
            # Test instantiation
            try:
                instance = exc_class("test message")
                if not hasattr(instance, 'error_code'):
                    logger.error(f"{exc_class.__name__} missing error_code attribute")
                    return False
                if not hasattr(instance, 'recovery_suggestion'):
                    logger.error(f"{exc_class.__name__} missing recovery_suggestion attribute")
                    return False
            except Exception as e:
                logger.error(f"Failed to instantiate {exc_class.__name__}: {e}")
                return False
        
        logger.info("GGUF exception hierarchy validation passed")
        return True
    
    except Exception as e:
        logger.error(f"Exception hierarchy validation failed: {e}")
        return False


# Performance monitoring for error handling
@dataclass
class ErrorMetrics:
    """Metrics for error handling performance."""
    total_errors: int = 0
    errors_by_type: Dict[str, int] = field(default_factory=dict)
    recovery_success_rate: float = 0.0
    average_recovery_time_ms: float = 0.0
    optimization_suggestions_used: int = 0
    
    def add_error(self, error: Exception, recovery_successful: bool = False, recovery_time_ms: float = 0.0):
        """Add an error to the metrics."""
        self.total_errors += 1
        error_type = type(error).__name__
        self.errors_by_type[error_type] = self.errors_by_type.get(error_type, 0) + 1
        
        if recovery_successful:
            # Update recovery success rate
            current_successes = self.recovery_success_rate * (self.total_errors - 1)
            self.recovery_success_rate = (current_successes + 1) / self.total_errors
            
            # Update average recovery time
            current_total_time = self.average_recovery_time_ms * (self.total_errors - 1)
            self.average_recovery_time_ms = (current_total_time + recovery_time_ms) / self.total_errors
        else:
            # Even for unsuccessful recovery, we still track the time if provided
            if recovery_time_ms > 0:
                current_total_time = self.average_recovery_time_ms * (self.total_errors - 1)
                self.average_recovery_time_ms = (current_total_time + recovery_time_ms) / self.total_errors
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            "total_errors": self.total_errors,
            "errors_by_type": self.errors_by_type.copy(),
            "recovery_success_rate": self.recovery_success_rate,
            "average_recovery_time_ms": self.average_recovery_time_ms,
            "optimization_suggestions_used": self.optimization_suggestions_used
        }


# Global error metrics instance
_error_metrics = ErrorMetrics()


def get_error_metrics() -> ErrorMetrics:
    """Get current error metrics."""
    return _error_metrics


def reset_error_metrics() -> None:
    """Reset error metrics."""
    global _error_metrics
    _error_metrics = ErrorMetrics()


# Context managers for error handling
class GGUFErrorHandler:
    """Context manager for GGUF error handling with automatic recovery."""
    
    def __init__(self, 
                 error_strategy: ErrorStrategy = ErrorStrategy.GRACEFUL,
                 fallback_value: Any = None,
                 context: str = "",
                 logger_instance: Optional[logging.Logger] = None):
        self.error_strategy = error_strategy
        self.fallback_value = fallback_value
        self.context = context
        self.logger = logger_instance or logger
        self.start_time = None
        self.error_occurred = False
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            self.error_occurred = True
            recovery_time_ms = (time.time() - self.start_time) * 1000
            
            # Convert to GGUF error if needed
            if isinstance(exc_val, Exception) and not isinstance(exc_val, GGUFError):
                gguf_error = create_gguf_error_from_llama_cpp_exception(exc_val)
            else:
                gguf_error = exc_val
            
            # Log the error
            log_gguf_error(gguf_error, self.context, self.logger)
            
            # Update metrics
            recovery_successful = self.error_strategy != ErrorStrategy.STRICT
            _error_metrics.add_error(gguf_error, recovery_successful, recovery_time_ms)
            
            # Handle according to strategy
            if self.error_strategy == ErrorStrategy.STRICT:
                return False  # Re-raise
            else:
                self.logger.info(f"Error handled gracefully, returning fallback value: {self.fallback_value}")
                return True  # Suppress exception
        
        return False
    
    def get_result(self, success_value: Any) -> Any:
        """Get the result value based on whether an error occurred."""
        return self.fallback_value if self.error_occurred else success_value


# Decorator for automatic GGUF error handling
def handle_gguf_errors(error_strategy: ErrorStrategy = ErrorStrategy.GRACEFUL,
                      fallback_value: Any = None,
                      context: str = ""):
    """
    Decorator for automatic GGUF error handling.
    
    Args:
        error_strategy: How to handle errors
        fallback_value: Value to return on error for graceful/silent strategies
        context: Context description for logging
        
    Returns:
        Decorated function
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            func_context = context or f"{func.__name__}"
            
            with GGUFErrorHandler(error_strategy, fallback_value, func_context) as handler:
                try:
                    result = func(*args, **kwargs)
                    return handler.get_result(result)
                except Exception as e:
                    # Let the context manager handle the error
                    raise
            
            # This will only be reached if error was handled gracefully
            return fallback_value
        
        return wrapper
    return decorator


# Export all public classes and functions
__all__ = [
    # Base error strategy
    'ErrorStrategy',
    
    # Base exception classes
    'LLMError', 'ModelError', 'GenerationError', 'ConfigurationError',
    'ResourceError', 'ValidationError', 'NetworkError', 'ToolExecutionError',
    'RAGError', 'ContextError',
    
    # GGUF-specific exceptions
    'GGUFError', 'GGUFModelLoadError', 'GGUFModelNotFoundError', 'GGUFModelInvalidError',
    'GGUFGenerationError', 'GGUFContextError', 'GGUFMemoryError', 'GGUFHardwareError',
    'GGUFConfigurationError', 'GGUFLibraryError', 'GGUFQuantizationError',
    'GGUFStreamingError', 'GGUFTokenizationError', 'GGUFNetworkError',
    'GGUFRAGError', 'GGUFToolError',
    
    # Error handling functions
    'handle_error', 'create_gguf_error_from_llama_cpp_exception',
    'handle_gguf_error_with_strategy', 'suggest_gguf_optimization',
    
    # Utility functions
    'get_error_recovery_suggestion', 'is_recoverable_error', 'get_error_context',
    'log_gguf_error', 'create_error_summary', 'validate_gguf_exception_hierarchy',
    
    # Metrics and monitoring
    'ErrorMetrics', 'get_error_metrics', 'reset_error_metrics',
    
    # Context managers and decorators
    'GGUFErrorHandler', 'handle_gguf_errors',
    
    # Compatibility with base framework
    'create_error_from_exception', 'handle_error_strategy'
]