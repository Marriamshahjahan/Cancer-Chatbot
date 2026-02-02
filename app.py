from fastapi import FastAPI
from transformers import pipeline

app = FastAPI()

generator = pipeline(
    "text-generation",
    model="mistralai/Mistral-7B-Instruct-v0.2"
)

SYSTEM_PROMPT = """
You are a medical assistant specialized ONLY in cancer-related topics.
If a question is not related to cancer, reply:
I am designed to answer only cancer-related questions.
"""

@app.post("/chat")
def chat(query: str):
    prompt = SYSTEM_PROMPT + "\nUser:" + query + "\nAssistant:"
    result = generator(prompt, max_new_tokens=200)
    answer = result[0]["generated_text"].split("Assistant:")[-1]
    return {"answer": answer}
