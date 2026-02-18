"""
Test script to verify LLM providers are working correctly
"""

import os
from dotenv import load_dotenv
from llm_providers import LLMFactory

# Load environment variables
load_dotenv()

def test_provider(provider_name: str):
    """Test a specific LLM provider"""
    print(f"\n=== Testing {provider_name.upper()} Provider ===")
    
    try:
        # Create provider
        llm = LLMFactory.create_provider(provider_name)
        print(f"✓ Successfully created {provider_name} provider")
        
        # Test basic generation
        test_prompt = "What is 2+2? Answer in one word."
        response = llm.generate(test_prompt, temperature=0.1)
        print(f"✓ Generation test passed")
        print(f"  Prompt: {test_prompt}")
        print(f"  Response: {response.strip()}")
        
        # Test streaming
        print(f"✓ Streaming test:")
        stream_prompt = "Count from 1 to 3, one number per line."
        for i, chunk in enumerate(llm.stream_generate(stream_prompt, temperature=0.1)):
            print(f"  Chunk {i+1}: {chunk.strip()}")
            if i >= 5:  # Limit output for testing
                break
        print(f"✓ Streaming test passed")
        
        return True
        
    except Exception as e:
        print(f"✗ Error testing {provider_name}: {str(e)}")
        return False

def main():
    """Test all available providers"""
    print("LLM Provider Test Suite")
    print("=" * 50)
    
    available_providers = LLMFactory.get_available_providers()
    print(f"Available providers: {', '.join(available_providers)}")
    
    results = {}
    for provider in available_providers:
        results[provider] = test_provider(provider)
    
    print("\n" + "=" * 50)
    print("TEST SUMMARY:")
    for provider, success in results.items():
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"  {provider.upper()}: {status}")
    
    print(f"\nTo use a provider, make sure you have the corresponding API key set in your .env file:")
    print("  - GEMINI_API_KEY for Gemini")
    print("  - OPENAI_API_KEY for OpenAI") 
    print("  - CLAUDE_API_KEY for Claude")

if __name__ == "__main__":
    main()
