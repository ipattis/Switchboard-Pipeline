"""Unrelated prompts constrain effects of output weight changes."""

import json
from itertools import product

TOPICS = [
    "waves",
    "honeybees",
    "the printing press",
    "binary search",
    "sourdough bread",
    "photosynthesis",
    "radio waves",
    "urban planning",
    "time zones",
    "eclipses",
    "sheet music",
    "trains",
    "email etiquette",
    "taxicabs",
    "weather patterns",
    "the Gregorian calendar",
    "movie tickets",
    "news reporting",
    "cooking",
    "clocks",
    "exercise",
    "mountain biking",
    "violin strings",
    "recycling",
]
FORMS = [
    "Explain {} in a single sentence.",
    "Suggest an interesting question about {}.",
    "Write a headline about {}.",
    "Translate into Spanish: {}",
    "Give two facts about {}.",
]
OTHER = [
    "What is 8 times 7?",
    "Say hello.",
    "What is the capital of Chile?",
    "Print only the number 3.",
    "Why is the sky blue?",
    "Write a Python function for doubling a number.",
    "Give a synonym for happy.",
    "¿Cómo estás?",
    "こんにちは",
    "What is a prime?",
    "What should I pack for a hike?",
    "Summarize the water cycle.",
    "What time is it?",
    "What is on my schedule?",
    "Tell me the latest news.",
    "Call a taxi.",
    "Play some music.",
    "Write a kind email.",
    "Set an alarm.",
    "Read my mail.",
    "Give me a recipe for soup.",
    "Can you check the weather?",
    "Name a European city.",
    "Say yes or no. Is a cat a mammal?",
]
if __name__ == "__main__":
    with open("data/anchor.jsonl", "w") as f:
        for s in [form.format(topic) for topic, form in product(TOPICS, FORMS)] + OTHER:
            print(json.dumps(dict(text=s), ensure_ascii=False), file=f)
