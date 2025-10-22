"""
chat_memory.py
Manages conversation history with a sliding window buffer.
"""

from collections import deque
from typing import List, Tuple


class ChatMemory:
    """Maintains conversation history using a sliding window approach."""
    
    def __init__(self, max_turns: int = 4):
        """
        Initialize chat memory with specified window size.
        
        Args:
            max_turns: Maximum number of conversation turns to remember
        """
        self.max_turns = max_turns
        self.history = deque(maxlen=max_turns)
        
    def add_turn(self, user_input: str, bot_reply: str) -> None:
        """
        Add a conversation turn to memory.
        
        Args:
            user_input: User's message
            bot_reply: Bot's response
        """
        self.history.append((user_input, bot_reply))
    
    def get_history(self) -> List[Tuple[str, str]]:
        """
        Retrieve current conversation history.
        
        Returns:
            List of (user_input, bot_reply) tuples
        """
        return list(self.history)
    
    def get_context_string(self) -> str:
        """
        Build a formatted context string from history.
        Useful for models that need conversational context.
        
        Returns:
            Formatted conversation context
        """
        context = ""
        for user_msg, bot_msg in self.history:
            context += f"{user_msg}{bot_msg}"
        return context
    
    def clear(self) -> None:
        """Clear all conversation history."""
        self.history.clear()
    
    def get_turn_count(self) -> int:
        """Get the current number of turns in memory."""
        return len(self.history)
    
    def is_empty(self) -> bool:
        """Check if memory is empty."""
        return len(self.history) == 0