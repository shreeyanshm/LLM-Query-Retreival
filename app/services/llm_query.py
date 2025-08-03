import google.generativeai as genai
from app.core.config import GEMINI_API_KEY


# Configure Gemini
genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel(model_name="gemini-2.0-flash")

def run_llm(vector_store, question):
    # Retrieve top documents
    docs = vector_store.similarity_search(question, k=5)
    context = "\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a domain expert AI. Based on the policy content below, answer the question clearly.

--- POLICY CONTENT START ---
{context}
--- POLICY CONTENT END ---

QUESTION: {question}
ANSWER:"""

    response = model.generate_content(prompt)
    return response.text.strip(), docs