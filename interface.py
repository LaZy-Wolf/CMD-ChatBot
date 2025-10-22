"""
interface.py
Command-line interface for the chatbot with conversation loop.
"""

import torch
from model_loader import ModelLoader
from chat_memory import ChatMemory


class ChatInterface:
    """Manages the CLI chatbot interface and conversation flow."""
    
    def __init__(self, model_name: str = "microsoft/DialoGPT-small", memory_turns: int = 4):
        """
        Initialize the chat interface.
        
        Args:
            model_name: Hugging Face model to use
            memory_turns: Number of conversation turns to remember
        """
        self.model_loader = ModelLoader(model_name)
        self.memory = ChatMemory(max_turns=memory_turns)
        self.chat_history_ids = None
        self.turn_counter = 0
        
    def setup(self) -> bool:
        """
        Load model and prepare for conversation.
        
        Returns:
            True if setup successful, False otherwise
        """
        return self.model_loader.load()
    
    def generate_reply(self, user_input: str) -> str:
        """
        Generate bot reply for user input while maintaining context.
        
        Args:
            user_input: User's message
            
        Returns:
            Bot's response
        """
        # Encode user input and append EOS token
        new_input_ids = self.model_loader.tokenizer.encode(
            user_input + self.model_loader.tokenizer.eos_token,
            return_tensors='pt'
        ).to(self.model_loader.device)
        
        # Append to chat history or start new
        if self.chat_history_ids is not None:
            bot_input_ids = torch.cat([self.chat_history_ids, new_input_ids], dim=-1)
        else:
            bot_input_ids = new_input_ids
        
        # IMPORTANT: Limit context to prevent degradation
        # Keep only last 500 tokens (roughly 3-4 turns)
        max_history_tokens = 500
        if bot_input_ids.shape[-1] > max_history_tokens:
            bot_input_ids = bot_input_ids[:, -max_history_tokens:]
        
        # Create attention mask
        attention_mask = torch.ones(bot_input_ids.shape, dtype=torch.long).to(self.model_loader.device)
        
        # Generate response with length limit
        self.chat_history_ids = self.model_loader.generate_response(
            bot_input_ids,
            attention_mask=attention_mask,
            max_length=bot_input_ids.shape[-1] + 100  # Limit response length
        )
        
        # Decode only the new response
        response_ids = self.chat_history_ids[:, bot_input_ids.shape[-1]:]
        bot_reply = self.model_loader.tokenizer.decode(
            response_ids[0],
            skip_special_tokens=True
        )
        
        # Clean up empty or very short responses
        if not bot_reply or len(bot_reply.strip()) < 2:
            bot_reply = "I'm not sure how to respond to that. Could you rephrase?"
        
        return bot_reply.strip()
    
    def reset_context(self):
        """Reset conversation context to prevent degradation."""
        self.chat_history_ids = None
        self.turn_counter = 0
    
    def run(self):
        """Main conversation loop."""
        print("\n" + "="*60)
        print("🤖 Local Chatbot - Type '/exit' to quit")
        print("="*60 + "\n")
        
        while True:
            try:
                # Get user input
                user_input = input("You: ").strip()
                
                # Check for exit command
                if user_input.lower() == '/exit':
                    print("\n👋 Exiting chatbot. Goodbye!")
                    break
                
                # Skip empty inputs
                if not user_input:
                    continue
                
                # Generate and display reply
                bot_reply = self.generate_reply(user_input)
                print(f"Bot: {bot_reply}\n")
                
                # Store in memory
                self.memory.add_turn(user_input, bot_reply)
                self.turn_counter += 1
                
                # Reset context every 5 turns to maintain quality
                # This is a trade-off: lose some context but keep coherent responses
                if self.turn_counter >= 5:
                    self.reset_context()
                    print("(Context refreshed for better responses)\n")
                
            except KeyboardInterrupt:
                print("\n\n👋 Interrupted. Exiting chatbot. Goodbye!")
                break
            except Exception as e:
                print(f"⚠️ Error: {e}")
                print("Let's try again...\n")


def main():
    """Entry point for the chatbot application."""
    # Initialize interface
    chatbot = ChatInterface(
        model_name="microsoft/DialoGPT-small",
        memory_turns=4
    )
    
    # Setup model
    if not chatbot.setup():
        print("Failed to load model. Exiting.")
        return
    
    # Start conversation loop
    chatbot.run()


if __name__ == "__main__":
    main()