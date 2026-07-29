import os
import google.generativeai as genai


def get_gemini_client():
    """Initialize Gemini client using the GEMINI_API_KEY environment variable.
    Returns a callable that can be used to generate a response from a prompt.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable not set")
    genai.configure(api_key=api_key)
    # Use the Gemini Pro model
    model = genai.GenerativeModel('gemini-pro')
    return model


def generate_response(prompt: str, context: str = "") -> str:
    """Generate a response from Gemini.
    The `context` (retrieved documents) is appended to the prompt.
    """
    model = get_gemini_client()
    full_prompt = f"Context:\n{context}\n\nUser Query: {prompt}" if context else prompt
    response = model.generate_content(full_prompt)
    return response.text
