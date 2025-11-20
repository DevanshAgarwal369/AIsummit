from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from openai import OpenAI
import os
import random
import uvicorn

# Load environment variables
load_dotenv()
client = OpenAI()

DATABASE_URL = os.getenv("DATABASE_URL")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")

engine = create_engine(DATABASE_URL, future=True, echo=False)
qdrant = QdrantClient(url=QDRANT_URL)

# ------------------ MODELS ------------------

class UserProfile(BaseModel):
    qualification: str
    skills: str
    rural: bool = False
    category: str = "GEN"

class InternshipQuery(BaseModel):
    city: str
    query: str
    user: UserProfile

# ------------------ FASTAPI APP ------------------

app = FastAPI(
    title="InterGenie Internship API",
    description="API backend for Internship Matching Engine"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

qdrant_cache = {}   # prevents reloading cities on each request


# ------------------ DATABASE UTILS ------------------

def fetch_internships_by_location(location: str):
    sql = text("""
        SELECT sr_no, company_name, role, stipend, location, duration, 
               skills_required, qualification
        FROM internships
        WHERE location LIKE :loc
    """)
    with engine.connect() as conn:
        result = conn.execute(sql, {"loc": f"%{location}%"}).mappings().all()
    return [dict(r) for r in result]


# ------------------ QDRANT UTILS ------------------

def create_collection_if_needed(collection_name: str):
    if not qdrant.collection_exists(collection_name):
        qdrant.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
        )
        return True
    return False


def embed_and_store(rows, collection_name: str):
    for r in rows:
        text_repr = (
            f"{r['company_name']} offers a {r['role']} internship in {r['location']} "
            f"for {r['duration']}. Stipend: {r.get('stipend','N/A')}. "
            f"Skills required: {r.get('skills_required','Not specified')}. "
            f"Qualification: {r.get('qualification','Not specified')}."
        )

        embedding = client.embeddings.create(
            model="text-embedding-3-small",
            input=text_repr
        ).data[0].embedding

        qdrant.upsert(
            collection_name=collection_name,
            points=[
                PointStruct(
                    id=int(r["sr_no"]),
                    vector=embedding,
                    payload=r
                )
            ]
        )


def search_internships(query, collection_name: str, top_k=30, diversify_k=20):
    embedding = client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    ).data[0].embedding

    results = qdrant.search(
        collection_name=collection_name,
        query_vector=embedding,
        limit=top_k,
        with_payload=True
    )

    all_results = [r.payload for r in results]

    if len(all_results) > diversify_k:
        selected = random.sample(all_results, diversify_k)
    else:
        selected = all_results

    return selected


# ------------------ LLM FILTER UTILS ------------------

def filter_with_llm(query_role: str, internships: list, final_count=6):

    internships_text = "\n".join(
        f"[{i+1}] {r['company_name']} - {r['role']} in {r['location']}, "
        f"Skills: {r.get('skills_required','N/A')}, Qualification: {r.get('qualification','N/A')}"
        for i, r in enumerate(internships)
    )

    prompt = f"""
    The user is looking for internships with this role focus: "{query_role}".

    Here are 20 possible internships:
    {internships_text}

    Pick the {final_count} internships that best match the role priority.
    Return ONLY a list of internship numbers (e.g. "1, 4, 7, 12").
    Return minimum 5 internships.
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are an internship selector AI. Only return numeric IDs."},
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    selected_ids = response.choices[0].message.content.strip()
    selected_ids = [int(x.strip()) for x in selected_ids.replace("\n", "").split(",") if x.strip().isdigit()]

    return [internships[i-1] for i in selected_ids if 1 <= i <= len(internships)]


# ------------------ ELIGIBILITY ------------------

def compare_qualification_with_llm(user_qual: str, required_qual: str) -> float:

    prompt = f"""
    Compare:
    User: {user_qual}
    Required: {required_qual}

    Respond ONLY: Higher, Equal, or Lower.
    """

    response = client.chat.completions.create(
        model="gpt-4.1",
        messages=[
            {"role": "system", "content": "Strict evaluator. Only return one word."},
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    verdict = response.choices[0].message.content.strip().lower()

    if "higher" in verdict:
        return 0.09
    if "equal" in verdict:
        return 0.0
    if "lower" in verdict:
        return -0.05
    return 0.0


def check_eligibility(user: dict, internship: dict, threshold=0.70):

    requirement_text = f"{internship.get('qualification','')} {internship.get('skills_required','')}"
    user_text = f"{user['qualification']} {user['skills']}"

    user_emb = client.embeddings.create(model="text-embedding-3-small", input=user_text).data[0].embedding
    req_emb  = client.embeddings.create(model="text-embedding-3-small", input=requirement_text).data[0].embedding

    dot = sum(u * v for u, v in zip(user_emb, req_emb))
    norm_u = sum(u*u for u in user_emb) ** 0.5
    norm_v = sum(v*v for v in req_emb) ** 0.5
    base_score = dot / (norm_u * norm_v)

    final_score = base_score

    # correct bonuses
    if user.get("rural"):
        final_score += 0.07
    if user.get("category") in ["SC", "ST", "OBC"]:
        final_score += 0.09

    qual_adjust = compare_qualification_with_llm(user['qualification'], internship.get('qualification', ''))
    final_score += qual_adjust

    return final_score >= threshold, round(final_score, 2), f"Base={round(base_score,2)}, Adj={round(qual_adjust,2)}, Final={round(final_score,2)}."


# ------------------ CROSS RECOMMENDATIONS ------------------

def cross_recommendations(query, collection_name, top_k=2):

    related_roles = {
        "ai": ["data science", "machine learning", "nlp", "deep learning"],
        "data science": ["ai", "machine learning", "data analytics"],
        "ml": ["ai", "data science", "computer vision"]
    }

    query_lower = query.lower()
    extras = []

    for key, related in related_roles.items():
        if key in query_lower:
            for role in related:
                extras.extend(search_internships(role, collection_name, top_k=top_k))
            break

    return extras


# ------------------ LLM SUMMARY ------------------

def generate_llm_answer(user, results_with_eval, extra_results):

    structured_text = "\n".join(
        f"""
Company: {r['company_name']}
Role: {r['role']}
Location: {r['location']}
Eligibility: {"Eligible" if e else "Not Eligible"} (score={s})
Reason: {reason}
""" for r, (e, s, reason) in results_with_eval
    )

    extra_text = "\n".join(
        f"{r['company_name']} - {r['role']} in {r['location']}"
        for r in extra_results
    ) if extra_results else "None"

    system_prompt = """
    You are InterGenie, a helpful career counselor.
    Keep responses under 100 words.
    """

    user_prompt = f"""
User: {user}

Internships:
{structured_text}

Extra opportunities:
{extra_text}

Provide 4–6 sentences summary.
"""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": user_prompt}],
        temperature=0.7
    )

    return response.choices[0].message.content.strip()


# ------------------ ROUTER ------------------

def route_query(query: str) -> str:

    role_keywords = [
        "developer","development","engineer","engineering","internship","ai","ml","data",
        "science","scientist","analytics","analyst","marketing","design","designer",
        "graphic","research","researcher","management","manager","consulting","finance",
        "accounting","content","writer","writing","editor","sales","product","machine learning"
    ]

    q = query.lower().strip()

    if any(word in q for word in role_keywords) and "internship" not in q:
        return "internship"

    prompt = f"""
    Decide if this is internship-related or general.
    Query: "{query}"
    Respond ONLY: internship / general
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role":"system","content":"Strict classifier."},
                  {"role":"user","content":prompt}],
        temperature=0
    )

    return response.choices[0].message.content.strip().lower()



# ------------------ API ENDPOINT ------------------

@app.post("/find-internships")
async def find_internships(payload: InternshipQuery):

    city = payload.city
    query = payload.query
    user = payload.user.model_dump()

    collection_name = f"{city.lower()}_internship"

    if collection_name not in qdrant_cache:
        is_new = create_collection_if_needed(collection_name)
        if is_new:
            rows = fetch_internships_by_location(city)
            if not rows:
                raise HTTPException(404, f"No internships found in {city}")
            embed_and_store(rows, collection_name)

        qdrant_cache[collection_name] = True

    # ROUTER
    path = route_query(query)

    if path == "general":
        return {
            "message": "I can only help with internships. Please ask about roles, cities, skills, etc."
        }

    candidates = search_internships(query, collection_name)

    results = filter_with_llm(query, candidates)

    results_with_eval = []
    formatted_results = []

    for r in results:
        eligible, score, reason = check_eligibility(user, r)
        results_with_eval.append((r, (eligible, score, reason)))

        formatted_results.append({
            "company_name": r['company_name'],
            "role": r['role'],
            "location": r['location'],
            "stipend": r['stipend'],
            "duration": r['duration'],
            "skills_required": r['skills_required'],
            "qualification": r['qualification'],
            "is_eligible": eligible,
            "eligibility_score": score,
            "reason": reason
        })

    extra = cross_recommendations(query, collection_name)
    formatted_extra = [
        {"company_name": r['company_name'], "role": r['role'], "location": r['location']}
        for r in extra
    ]

    advice = generate_llm_answer(user, results_with_eval, extra)

    return {
        "main_internships": formatted_results,
        "extra_recommendations": formatted_extra,
        "advice": advice
    }


# ------------------ RUN ------------------

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
