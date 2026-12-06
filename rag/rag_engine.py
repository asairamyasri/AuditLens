
import os
from google import genai
from google.genai import types

from rag.vector_store import PolicyVectorStore


class AuditLensRAG:
    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set!")

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=20000)
        )

        # Initialize the policy vector store
        self.vector_store = PolicyVectorStore()

    def index_documents(self, chunks):
        self.vector_store.build(chunks)

    def ask(self, question, case_context=""):
        if not question.strip():
            raise ValueError("Please enter a question.")

        retrieved = self.vector_store.search(question, top_k=3)

        if not retrieved:
            raise ValueError("No relevant policy passages were retrieved.")

        context_parts = []

        for i, item in enumerate(retrieved, start=1):
            context_parts.append(
                f"[Source {i}: {item['source']}, "
                f"Page {item['page']}]\n{item['text']}"
            )

        policy_context = "\n\n".join(context_parts)

        prompt = f"""
You are AuditLens Copilot, an assistant for financial auditors.

Use only the supplied policy excerpts for policy-related claims.
Do not invent policy rules or approval limits.
Never claim a transaction is fraudulent.
Distinguish potential risk indicators from proven violations.
Suggest practical audit verification steps.
Cite sources using document name and page number.

AUDIT INVESTIGATION CONTEXT:
{case_context if case_context.strip() else "No specific case details supplied."}

RETRIEVED POLICY EXCERPTS:
{policy_context}

AUDITOR QUESTION:
{question}

Write your answer using these headings:
- Assessment
- Relevant policy evidence
- Recommended audit checks
- Limitations
"""

        response = self.client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=1000
            )
        )

        return {
            "answer": response.text or "The model returned an empty response.",
            "sources": retrieved
        }
