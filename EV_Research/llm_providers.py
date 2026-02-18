"""
LLM Provider Interface supporting multiple models (Gemini, ChatGPT, Claude)
"""

from abc import ABC, abstractmethod
from typing import Dict, Generator, Optional
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class LLMProvider(ABC):
    """Abstract base class for LLM providers"""
    
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate response from the model"""
        pass
    
    @abstractmethod
    def stream_generate(self, prompt: str, **kwargs) -> Generator[str, None, None]:
        """Stream response from the model"""
        pass


class GeminiProvider(LLMProvider):
    """Google Gemini API provider"""
    
    def __init__(self, model_name: str = "gemini-1.5-flash"):
        self.model_name = model_name
        self.api_key = os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables")
        
        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel(model_name)
        except ImportError:
            raise ImportError("Please install: pip install google-generativeai")
    
    def generate(self, prompt: str, temperature: float = 0.7, **kwargs) -> str:
        """Generate response using Gemini"""
        try:
            response = self.model.generate_content(
                prompt,
                generation_config={
                    "temperature": temperature,
                }
            )
            return response.text
        except Exception as e:
            raise Exception(f"Gemini API error: {str(e)}")
    
    def stream_generate(self, prompt: str, temperature: float = 0.7, **kwargs) -> Generator[str, None, None]:
        """Stream response using Gemini"""
        try:
            response = self.model.generate_content(
                prompt,
                generation_config={
                    "temperature": temperature,
                },
                stream=True
            )
            for chunk in response:
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            yield f"Error: {str(e)}"


class OpenAIProvider(LLMProvider):
    """OpenAI ChatGPT API provider"""
    
    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        self.model_name = model_name
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=self.api_key)
        except ImportError:
            raise ImportError("Please install: pip install openai")
    
    def generate(self, prompt: str, temperature: float = 0.7, **kwargs) -> str:
        """Generate response using OpenAI"""
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature
            )
            return response.choices[0].message.content
        except Exception as e:
            raise Exception(f"OpenAI API error: {str(e)}")
    
    def stream_generate(self, prompt: str, temperature: float = 0.7, **kwargs) -> Generator[str, None, None]:
        """Stream response using OpenAI"""
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                stream=True
            )
            for chunk in response:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            yield f"Error: {str(e)}"


class ClaudeProvider(LLMProvider):
    """Anthropic Claude API provider"""
    
    def __init__(self, model_name: str = "claude-3-haiku-20240307"):
        self.model_name = model_name
        self.api_key = os.getenv("CLAUDE_API_KEY")
        if not self.api_key:
            raise ValueError("CLAUDE_API_KEY not found in environment variables")
        
        try:
            from anthropic import Anthropic
            self.client = Anthropic(api_key=self.api_key)
        except ImportError:
            raise ImportError("Please install: pip install anthropic")
    
    def generate(self, prompt: str, temperature: float = 0.7, **kwargs) -> str:
        """Generate response using Claude"""
        try:
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=1000,
                temperature=temperature,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            return response.content[0].text
        except Exception as e:
            raise Exception(f"Claude API error: {str(e)}")
    
    def stream_generate(self, prompt: str, temperature: float = 0.7, **kwargs) -> Generator[str, None, None]:
        """Stream response using Claude"""
        try:
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=1000,
                temperature=temperature,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                stream=True
            )
            for chunk in response:
                if chunk.type == "content_block_delta" and chunk.delta.text:
                    yield chunk.delta.text
        except Exception as e:
            yield f"Error: {str(e)}"


class LLMFactory:
    """Factory class to create LLM providers"""
    
    _providers = {
        "gemini": GeminiProvider,
        "openai": OpenAIProvider,
        "claude": ClaudeProvider
    }
    
    @classmethod
    def create_provider(cls, provider_name: str, model_name: Optional[str] = None) -> LLMProvider:
        """Create an LLM provider instance"""
        provider_name = provider_name.lower()
        
        if provider_name not in cls._providers:
            available = ", ".join(cls._providers.keys())
            raise ValueError(f"Provider '{provider_name}' not available. Available providers: {available}")
        
        provider_class = cls._providers[provider_name]
        
        # Use default model if none specified
        if model_name:
            return provider_class(model_name)
        else:
            return provider_class()
    
    @classmethod
    def get_available_providers(cls) -> list:
        """Get list of available providers"""
        return list(cls._providers.keys())
    
    @classmethod
    def get_default_models(cls) -> Dict[str, str]:
        """Get default models for each provider"""
        return {
            "gemini": "gemini-1.5-flash",
            "openai": "gpt-3.5-turbo",
            "claude": "claude-3-haiku-20240307"
        }
