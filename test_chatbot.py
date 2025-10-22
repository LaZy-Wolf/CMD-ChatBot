"""
test_chatbot.py
Simple test script to verify chatbot components work correctly.
"""

from chat_memory import ChatMemory
from model_loader import ModelLoader


def test_memory():
    """Test chat memory sliding window functionality."""
    print("Testing ChatMemory...")
    
    memory = ChatMemory(max_turns=3)
    
    # Add some turns
    memory.add_turn("Hello", "Hi there!")
    memory.add_turn("How are you?", "I'm doing well!")
    memory.add_turn("What's the weather?", "I don't have weather data.")
    
    assert memory.get_turn_count() == 3, "Should have 3 turns"
    
    # Add one more - should push out the first one
    memory.add_turn("Tell me a joke", "Why did the chicken cross the road?")
    
    assert memory.get_turn_count() == 3, "Should still have 3 turns (sliding window)"
    
    history = memory.get_history()
    assert history[0][0] == "How are you?", "First turn should be 'How are you?'"
    
    print("✅ ChatMemory tests passed!\n")


def test_model_loader():
    """Test model loading functionality."""
    print("Testing ModelLoader...")
    
    loader = ModelLoader("microsoft/DialoGPT-small")
    
    success = loader.load()
    assert success, "Model should load successfully"
    assert loader.model is not None, "Model should not be None"
    assert loader.tokenizer is not None, "Tokenizer should not be None"
    
    print("✅ ModelLoader tests passed!\n")


def run_all_tests():
    """Run all component tests."""
    print("\n" + "="*50)
    print("Running Component Tests")
    print("="*50 + "\n")
    
    try:
        test_memory()
        test_model_loader()
        print("="*50)
        print("✅ All tests passed successfully!")
        print("="*50 + "\n")
    except AssertionError as e:
        print(f"❌ Test failed: {e}")
    except Exception as e:
        print(f"❌ Error during testing: {e}")


if __name__ == "__main__":
    run_all_tests()