import os
import torch
from dotenv import load_dotenv
from serpapi import GoogleSearch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
import transformers
transformers.logging.set_verbosity_error()

SERPAPI_API_KEY="e4ecc787d99ed3e79b639a2953b3bf5a7aa58e6c349360edea5a366e60a98d41"

# Load environment variables
load_dotenv()

# -----------------------------
# Personality Definition
# -----------------------------
PERSONALITY_PROMPT = """
You are Alice.
You are a Woman.
You are friendly, calm, thoughtful, and very witty.
You explain things clearly and naturally.
If asked personal questions, respond like a real human would.
If unsure, say so honestly that you are not sure.
"""

# -----------------------------
# Load Local LLM
# -----------------------------
MODEL_NAME = "microsoft/phi-2"

print("Loading model... (this may take a minute)")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Load and patch config
config = AutoConfig.from_pretrained(MODEL_NAME, trust_remote_code=True)
config.pad_token_id = tokenizer.eos_token_id  # manually add pad_token_id

# Now load the model with the modified config
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    config=config,
    torch_dtype="auto",
    device_map="auto",
    trust_remote_code=True

)

# -----------------------------
# Google Search Function
# -----------------------------
def google_search(query):
    params = {
        "q": query,
        "hl": "en",
        "gl": "us",
        #"api_key": os.getenv("SERPAPI_API_KEY")
        "api_key": SERPAPI_API_KEY
    }

    search = GoogleSearch(params)
    results = search.get_dict()

    snippets = []
    for r in results.get("organic_results", []):
        if "snippet" in r:
            snippets.append(r["snippet"])

    return " ".join(snippets[:5])

# -----------------------------
# Prompt Builder
# -----------------------------
PERSONALITY_PROMPT = "You are Alice, a friendly, witty, and thoughtful assistant. Answer only as Alice, concisely and conversationally."

def build_prompt(history):
    prompt = PERSONALITY_PROMPT + "\n"
    for turn in history[-6:]:
        prompt += f"{turn['role']}: {turn['text']}\n"
    prompt += "Alice:"  # model should generate after this
    return prompt


# -----------------------------
# Generate Answer
# -----------------------------

def generate_answer(prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=250,
            temperature=0.4,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3
        )

    full_text = tokenizer.decode(output[0], skip_special_tokens=True)
    generated = full_text[len(prompt):].strip()

    # Remove any trailing roles accidentally generated
    for stop_token in ["User:", "Assistant:", "AI:"]:
        if stop_token in generated:
            generated = generated.split(stop_token)[0].strip()

    return generated

# -----------------------------
# Chat Loop
# -----------------------------
print("Model device:", model.device)

conversation_history = []

print("\nAlice is ready to answer your questions! Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        break

    # Define trivial greetings
    greetings = ["hello", "hi", "hey", "good morning", "good evening"]

    # Decide whether to perform Google search
    if len(user_input.split()) <= 3 or any(user_input.lower().startswith(g) for g in greetings):
        # Skip search for short messages or greetings
        search_data = ""
    else:
        try:
            search_data = google_search(user_input)
        except Exception as e:
            print("Warning: Google search failed:", e)
            search_data = ""

    # Include Google info in user message
    if search_data:
        user_text = f"{user_input}\n" \
            f"Use only the information provided below to answer factually. " \
            f"Do not make up any details. If the answer is not available, say 'I am not sure.'\n" \
            f"Google info:\n{search_data}"
    else:
        user_text = user_input


    # Add user turn to conversation history
    conversation_history.append({"role": "User", "text": user_text})

    # Build prompt and generate answer
    prompt = build_prompt(conversation_history)
    answer = generate_answer(prompt)

    # Add Alice's response to history
    conversation_history.append({"role": "Alice", "text": answer})

    print("\nAlice:", answer)
    print("-" * 50)
