from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import chromadb
from cerebras.cloud.sdk import Cerebras
import os, time, json, re
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

app = FastAPI(title="AI Schemes API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

print("⏳ Loading models...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
chroma_client = chromadb.PersistentClient(path="db/chroma")
collection = chroma_client.get_collection("schemes")
cerebras = Cerebras(api_key=os.environ.get("CEREBRAS_API_KEY"))
print("✅ All models loaded!")

# ─── Request Models ───────────────────────────────────────────
class SearchRequest(BaseModel):
    query: str
    top_k: int = 5

class SimplifyRequest(BaseModel):
    scheme_text: str

class EligibilityRequest(BaseModel):
    scheme_text: str
    user_profile: dict

class WizardRequest(BaseModel):
    goal: str
    answers: dict

# ─── Cerebras Helper ──────────────────────────────────────────
def call_cerebras_with_retry(messages, retries=3, wait=5):
    for attempt in range(retries):
        try:
            response = cerebras.chat.completions.create(
                model="gpt-oss-120b",
                messages=messages,
            )
            return response.choices[0].message.content
        except Exception as e:
            if "429" in str(e) and attempt < retries - 1:
                print(f"⚠️ Rate limited. Retrying in {wait}s... (attempt {attempt+1}/{retries})")
                time.sleep(wait)
                wait *= 2
            else:
                raise e

# ─── Routes ───────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "AI Schemes API is running 🚀"}

@app.post("/search")
def search_schemes(req: SearchRequest):
    query_embedding = embedder.encode(req.query).tolist()
    results = collection.query(query_embeddings=[query_embedding], n_results=req.top_k)
    chunks = results["documents"][0]
    sources = [m["source"] for m in results["metadatas"][0]]
    context = "\n\n".join(chunks)
    answer = call_cerebras_with_retry([
        {"role": "system", "content": "You are an expert on Indian government schemes. Answer based only on the context provided. Be concise and helpful."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {req.query}"}
    ])
    return {"query": req.query, "answer": answer, "sources": list(set(sources))}

@app.post("/simplify")
def simplify_scheme(req: SimplifyRequest):
    answer = call_cerebras_with_retry([
        {"role": "system", "content": """You are an expert at explaining Indian government schemes to common citizens.
Simplify the given scheme text into:
1. What is this scheme? (1 simple sentence)
2. Who can apply? (bullet points)
3. What do you get? (bullet points)
4. How to apply? (simple steps)
Use very simple language. Avoid jargon."""},
        {"role": "user", "content": f"Simplify this scheme:\n\n{req.scheme_text}"}
    ])
    return {"simplified": answer}

@app.post("/eligibility")
def check_eligibility(req: EligibilityRequest):
    answer = call_cerebras_with_retry([
        {"role": "system", "content": """You are an eligibility checker for Indian government schemes.
Given a scheme description and a user profile, determine:
1. Is Eligible: YES or NO
2. Reasons: Why they are or aren't eligible
3. Missing Info: What information is missing to fully determine eligibility
4. Next Steps: What should they do next
Be direct and simple. Use plain language."""},
        {"role": "user", "content": f"Scheme:\n{req.scheme_text}\n\nUser Profile:\n{req.user_profile}"}
    ])
    return {"eligible": answer}

@app.get("/schemes")
def get_all_schemes():
    # Search for each category separately to get more schemes
    categories_to_search = [
        ("Loans & Finance", "loan finance credit MSME micro small business"),
        ("Women Entrepreneurs", "women entrepreneur scheme female business"),
        ("Manufacturing", "manufacturing industry production factory"),
        ("Skill Development", "skill training education vocational learning"),
        ("Rural & Agriculture", "rural agriculture farmer crop village"),
        ("Technology & Innovation", "technology innovation startup digital IT"),
        ("Health & Welfare", "health welfare medical insurance pension"),
        ("Education & Scholarship", "education scholarship student study"),
        ("General Support", "general support subsidy grant employment"),
    ]

    result_categories = []

    for cat_name, search_query in categories_to_search:
        # Search ChromaDB for each category
        query_embedding = embedder.encode(search_query).tolist()
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=15
        )
        chunks = results["documents"][0]
        context = "\n\n".join(chunks)[:3000]

        answer = call_cerebras_with_retry([
            {
                "role": "system",
                "content": f"""Extract scheme names from the text that belong to the category: {cat_name}.
Return ONLY valid JSON, nothing else:
{{"schemes": ["Scheme Name 1", "Scheme Name 2", "Scheme Name 3"]}}
Rules:
- Only include actual scheme names, not descriptions
- Maximum 8 schemes
- Only schemes relevant to {cat_name}
- If none found, return {{"schemes": []}}"""
            },
            {
                "role": "user",
                "content": f"Extract {cat_name} scheme names from:\n\n{context}"
            }
        ])

        try:
            json_match = re.search(r'\{.*\}', answer, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                schemes = data.get("schemes", [])
                if schemes:
                    result_categories.append({
                        "name": cat_name,
                        "icon": "",
                        "schemes": schemes
                    })
        except:
            pass

    return {"categories": result_categories}

@app.post("/wizard")
def wizard(req: WizardRequest):
    query_embedding = embedder.encode(req.goal).tolist()
    results = collection.query(query_embeddings=[query_embedding], n_results=10)
    chunks = results["documents"][0]
    context = "\n\n".join(chunks)
    context = context[:3000]

    answer = call_cerebras_with_retry([
        {
            "role": "system",
            "content": """You are a strict Indian government scheme advisor.
Based on the user's EXACT goal and their specific answers, find ONLY schemes that directly match.
DO NOT include unrelated schemes.
Return ONLY valid JSON, nothing else:
{
  "matched_schemes": [
    {
      "name": "Exact Scheme Name",
      "category": "Category",
      "match_percent": 90,
      "reason": "Specific reason why this matches their answers",
      "benefit": "Exact benefit amount or description"
    }
  ]
}
Rules:
- Only include schemes with match_percent above 60
- Maximum 5 schemes
- Reason must reference the user's specific answers
- If no schemes match well, return empty array"""
        },
        {
            "role": "user",
            "content": f"Goal: {req.goal}\nUser's specific answers: {req.answers}\n\nAvailable schemes:\n{context}\n\nFind ONLY schemes that match this specific goal and answers."
        }
    ])

    try:
        json_match = re.search(r'\{.*\}', answer, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
        return {"matched_schemes": []}
    except:
        return {"matched_schemes": [], "raw": answer}