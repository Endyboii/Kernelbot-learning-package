"""
Examples of using kernelbot_ml package

Pure Python ML learning examples - no dependencies required!
"""

# Example 1: Basic learning and chatting
def example_basic():
    """Learn from text and generate responses."""
    from kernelbot_ml import LearningChatbot
    
    bot = LearningChatbot("MyBot")
    
    # Learn from text
    bot.learn("Hello there! How are you today?")
    bot.learn("The weather is nice today")
    
    # Chat
    response = bot.chat("Hello")
    print(f"Bot: {response['response']}")
    
    # Check fluency
    stats = bot.get_statistics()
    print(f"Fluency: {stats['fluency_level']}")
    print(f"Tokens learned: {stats['tokens_seen']}")


# Example 2: Learn from Q&A pairs
def example_qa_learning():
    """Learn from question-answer pairs."""
    from kernelbot_ml import LearningChatbot
    
    bot = LearningChatbot("QABot")
    
    qa_pairs = [
        {"input": "what is python", "output": "Python is a programming language"},
        {"input": "what is machine learning", "output": "ML enables computers to learn from data"},
        {"input": "hello", "output": "Hi there!"},
    ]
    
    result = bot.learn_from_qa(qa_pairs)
    print(result)
    
    # Generate response
    response = bot.chat("What is Python?")
    print(f"Response: {response['response']}")


# Example 3: Save and load bot state
def example_persistence():
    """Save and load learned knowledge."""
    from kernelbot_ml import LearningChatbot
    
    # Create and train
    bot1 = LearningChatbot("Bot1")
    bot1.learn("Machine learning is fascinating")
    bot1.learn("Python is awesome")
    
    # Save
    bot1.save_state("learned_knowledge")
    print("Bot state saved")
    
    # Later, load in new bot
    bot2 = LearningChatbot("Bot2")
    bot2.load_state("learned_knowledge")
    
    response = bot2.chat("Machine")
    print(f"Loaded bot response: {response['response']}")


# Example 4: Using SimpleLLM directly
def example_simple_llm():
    """Use SimpleLLM for direct token-based text generation."""
    from kernelbot_ml import SimpleLLM
    
    model = SimpleLLM(vocab_size=5000, max_context=10)
    
    # Train
    texts = [
        "Deep learning revolutionizes AI",
        "Neural networks process information",
        "Artificial intelligence is transforming technology"
    ]
    model.train(texts)
    
    # Generate
    generated = model.generate("Deep", max_length=15, temperature=0.8)
    print(f"Generated: {generated}")
    
    # Check fluency
    print(f"Fluency: {model.get_fluency_level()}")


# Example 5: Reinforcement learning
def example_reinforcement():
    """Learn the same text multiple times for reinforcement."""
    from kernelbot_ml import LearningChatbot
    
    bot = LearningChatbot("ReinforcedBot")
    
    # Learn with weight to emphasize patterns
    bot.learn("The quick brown fox jumps", weight=3)  # Learn 3 times
    
    response = bot.chat("quick")
    print(f"Response: {response['response']}")
    
    stats = bot.get_statistics()
    print(f"Tokens: {stats['tokens_seen']}")


# Example 6: Conversation history
def example_history():
    """Track conversation history."""
    from kernelbot_ml import LearningChatbot
    
    bot = LearningChatbot("HistoryBot")
    bot.learn("Hello! I'm here to help")
    
    # Multiple chats
    bot.chat("Hello")
    bot.chat("How are you")
    bot.chat("Goodbye")
    
    # Get history
    history = bot.get_history()
    print(f"Conversations: {len(history)}")
    for exchange in history:
        print(f"  User: {exchange['user']}")
        print(f"  Bot: {exchange['bot']}")


# Example 7: Temperature-based response variety
def example_temperature():
    """Control response randomness with temperature."""
    from kernelbot_ml import SimpleLLM
    
    model = SimpleLLM()
    model.train(["The cat sat on the mat", "Cats love to play"])
    
    print("Low temperature (deterministic):")
    print(model.generate("The cat", max_length=5, temperature=0.1))
    
    print("\nHigh temperature (creative):")
    print(model.generate("The cat", max_length=5, temperature=1.5))


if __name__ == "__main__":
    print("=" * 50)
    print("kernelbot_ml Examples")
    print("=" * 50)
    
    print("\n[1] Basic Learning & Chatting")
    print("-" * 50)
    example_basic()
    
    print("\n[2] Question-Answer Learning")
    print("-" * 50)
    example_qa_learning()
    
    print("\n[3] Persistence")
    print("-" * 50)
    example_persistence()
    
    print("\n[4] SimpleLLM Direct Usage")
    print("-" * 50)
    example_simple_llm()
    
    print("\n[5] Reinforcement Learning")
    print("-" * 50)
    example_reinforcement()
    
    print("\n[6] Conversation History")
    print("-" * 50)
    example_history()
    
    print("\n[7] Temperature Control")
    print("-" * 50)
    example_temperature()
    
    print("\n" + "=" * 50)
    print("All examples complete!")
