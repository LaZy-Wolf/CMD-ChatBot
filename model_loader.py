"""
model_loader.py
Handles loading and initialization of the Hugging Face model and tokenizer.
"""

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


class ModelLoader:
    """Loads and manages the conversational language model."""
    
    def __init__(self, model_name: str = "microsoft/DialoGPT-small"):
        """
        Initialize the model loader with specified model.
        
        Args:
            model_name: Hugging Face model identifier
        """
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
    def load(self):
        """Load the model and tokenizer from Hugging Face."""
        print(f"Loading model: {self.model_name}...")
        print(f"Running on: {self.device.upper()}")
        
        try:
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            # DialoGPT needs pad_token set to eos_token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()  # Set to evaluation mode
            
            print("Model loaded successfully!\n")
            return True
            
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def generate_response(self, input_ids, attention_mask, max_length: int = 1000):
        """
        Generate a response given input token IDs.
        
        Args:
            input_ids: Tokenized input tensor
            attention_mask: Attention mask tensor
            max_length: Maximum length of generated sequence
            
        Returns:
            Generated token IDs
        """
        with torch.no_grad():
            output = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_length=max_length,
                pad_token_id=self.tokenizer.pad_token_id,
                do_sample=True,
                top_p=0.92,
                top_k=50,
                temperature=0.75
            )
        return output