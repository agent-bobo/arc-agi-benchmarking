"""Unit tests for the Gemini adapter with Interactions API."""
import pytest
from unittest.mock import Mock, MagicMock, patch
import os

# Set dummy API key for testing
os.environ["GOOGLE_API_KEY"] = "test-api-key"

from arc_agi_benchmarking.adapters.gemini import GeminiAdapter, _StreamResponse


class MockUsageMetadata:
    """Mock usage metadata from Gemini API."""
    def __init__(self):
        self.prompt_token_count = 100
        self.candidates_token_count = 50
        self.thoughts_token_count = 0
        self.total_token_count = 150


class MockResponse:
    """Mock response from Gemini API."""
    def __init__(self, text="Test response"):
        self.text = text
        self.usage_metadata = MockUsageMetadata()


class MockChat:
    """Mock chat session."""
    def __init__(self):
        self.response = MockResponse()
    
    def send_message(self, message, config=None):
        return self.response
    
    def send_message_stream(self, message, config=None):
        # Yield a few chunks
        for i in range(3):
            chunk = Mock()
            chunk.text = f"chunk{i}"
            chunk.usage_metadata = MockUsageMetadata() if i == 2 else None
            yield chunk


class MockChats:
    """Mock chats interface."""
    def create(self, model, config=None, history=None):
        return MockChat()


class MockClient:
    """Mock Gemini client."""
    def __init__(self, api_key=None):
        self.chats = MockChats()


@pytest.fixture
def adapter():
    """Create a GeminiAdapter with mocked client."""
    with patch('arc_agi_benchmarking.adapters.gemini.genai.Client', MockClient):
        # Use a simpler config without thinking features
        adapter = GeminiAdapter("gemini-2-0-flash-001")
        return adapter


def test_adapter_init(adapter):
    """Test adapter initialization."""
    assert adapter.client is not None
    assert "gemini" in adapter.model_config.model_name.lower() or "gemini" in adapter.model_config.provider.lower()


def test_build_chat_history(adapter):
    """Test _build_chat_history helper."""
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
        {"role": "user", "content": "How are you?"}
    ]
    
    history, last_message = adapter._build_chat_history(messages)
    
    assert last_message == "How are you?"
    assert len(history) == 2
    assert history[0].role == "user"
    assert history[1].role == "model"  # assistant -> model


def test_build_chat_history_single_message(adapter):
    """Test _build_chat_history with single message."""
    messages = [{"role": "user", "content": "Hello"}]
    
    history, last_message = adapter._build_chat_history(messages)
    
    assert last_message == "Hello"
    assert len(history) == 0


def test_build_chat_history_with_system(adapter):
    """Test _build_chat_history ignores system messages."""
    messages = [
        {"role": "system", "content": "You are helpful"},
        {"role": "user", "content": "Hello"}
    ]
    
    history, last_message = adapter._build_chat_history(messages)
    
    assert last_message == "Hello"
    assert len(history) == 0  # system message not included


def test_chat_completion(adapter):
    """Test non-streaming chat completion."""
    messages = [{"role": "user", "content": "Hello"}]
    
    response = adapter.chat_completion(messages)
    
    assert response is not None
    assert response.text == "Test response"
    assert response.usage_metadata.prompt_token_count == 100


def test_chat_completion_stream(adapter):
    """Test streaming chat completion."""
    messages = [{"role": "user", "content": "Hello"}]
    
    response = adapter.chat_completion_stream(messages)
    
    assert response is not None
    assert isinstance(response, _StreamResponse)
    assert response.text == "chunk0chunk1chunk2"


def test_make_prediction(adapter):
    """Test make_prediction returns valid Attempt."""
    attempt = adapter.make_prediction(
        prompt="Test prompt",
        task_id="test-task",
        test_id="test-1",
        pair_index=0
    )
    
    assert attempt is not None
    assert attempt.answer == "Test response"
    assert attempt.metadata.provider == "gemini"
    assert attempt.metadata.task_id == "test-task"
    assert attempt.metadata.usage.prompt_tokens == 100
    assert attempt.metadata.usage.completion_tokens == 50


def test_make_prediction_streaming(adapter):
    """Test make_prediction with streaming enabled."""
    adapter.model_config.kwargs['stream'] = True
    
    attempt = adapter.make_prediction(
        prompt="Test prompt",
        task_id="test-task"
    )
    
    assert attempt is not None
    assert attempt.answer == "chunk0chunk1chunk2"
    
    # Clean up
    del adapter.model_config.kwargs['stream']


def test_create_chat_session(adapter):
    """Test _create_chat_session helper."""
    history = []
    config_params = {"temperature": 0.7}
    
    chat = adapter._create_chat_session(history, config_params)
    
    assert chat is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
