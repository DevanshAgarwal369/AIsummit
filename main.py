from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from openai import OpenAI
import os
import random

# Load environment variables
load_dotenv()
client = OpenAI()

DATABASE_URL = os.getenv("DATABASE_URL")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")

engine = create_engine(DATABASE_URL, future=True, echo=False)
qdrant = QdrantClient(url=QDRANT_URL)


# ----------------- DATABASE UTILS -----------------
def get_all_cities():
    sql = text("SELECT DISTINCT location FROM internships")
    with engine.connect() as conn:
        result = conn.execute(sql).scalars().all()
    return [r.strip() for r in result if r]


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


# ----------------- QDRANT UTILS -----------------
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
        text_repr = f"{r['company_name']} offers a {r['role']} internship in {r['location']} " \
                    f"for {r['duration']}. Stipend: {r.get('stipend','N/A')}. " \
                    f"Skills required: {r.get('skills_required','Not specified')}. " \
                    f"Qualification: {r.get('qualification','Not specified')}."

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
    """
    Fetch top internships from Qdrant.
    Add controlled randomness so results vary each time.
    """
    embedding = client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    ).data[0].embedding

    results = qdrant.search(
        collection_name=collection_name,
        query_vector=embedding,
        limit=top_k,   # fetch more than needed
        with_payload=True
    )

    all_results = [r.payload for r in results]

    # ✅ Randomize selection but still biased towards top results
    if len(all_results) > diversify_k:
        selected = random.sample(all_results, diversify_k)
    else:
        selected = all_results

    return selected


def filter_with_llm(query_role: str, internships: list, final_count=6):
    """
    Use LLM to filter top N internships based on role priority.
    Input: query role + 20 internships
    Output: 6 best-matching internships
    """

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
    Consider the title, skills, and qualifications.
    Return ONLY a list of internship numbers (e.g., "1, 4, 7, 12, 18").
    return minimum 5 internship. not less than that and be precise with the role.
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are an internship selector AI. Only return IDs of best matching internships return minimum 5 internships."},
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    selected_ids = response.choices[0].message.content.strip()
    selected_ids = [int(x.strip()) for x in selected_ids.replace("\n", "").split(",") if x.strip().isdigit()]

    return [internships[i-1] for i in selected_ids if 1 <= i <= len(internships)]


# ----------------- ELIGIBILITY -----------------
def compare_qualification_with_llm(user_qual: str, required_qual: str) -> float:
    if not required_qual or not user_qual:
        return 0.0

    prompt = f"""
    Compare two qualifications:
    User Qualification: {user_qual}
    Required Qualification: {required_qual}

    Decide if the user's qualification is:
    - Higher (better or more advanced)
    - Equal
    - Lower (less than required)

    Respond ONLY with one word: Higher, Equal, or Lower.
    """

    response = client.chat.completions.create(
        model="gpt-4.1",
        messages=[{"role": "system", "content": "You are a strict academic evaluator which evaluate based on the qualification and respond only with one word."},
                  {"role": "user", "content": prompt}],
        temperature=0
    )

    verdict = response.choices[0].message.content.strip().lower()

    if "higher" in verdict:
        return 0.09
    elif "equal" in verdict:
        return 0.0
    elif "lower" in verdict:
        return -0.05
    return 0.0


def check_eligibility(user: dict, internship: dict, assigned_count: dict, threshold: float = 0.70):
    requirement_text = f"{internship.get('qualification','')} {internship.get('skills_required','')}"
    user_text = f"{user['qualification']} {user['skills']}"

    user_embedding = client.embeddings.create(
        model="text-embedding-3-small",
        input=user_text
    ).data[0].embedding

    req_embedding = client.embeddings.create(
        model="text-embedding-3-small",
        input=requirement_text
    ).data[0].embedding

    dot = sum(u * v for u, v in zip(user_embedding, req_embedding))
    norm_u = sum(u * u for u in user_embedding) ** 0.5
    norm_v = sum(v * v for v in req_embedding) ** 0.5
    base_score = dot / (norm_u * norm_v)

    final_score = base_score

    # ✅ Rural / category bonus
    if user.get("rural"):
        final_score += 0.07
    if user.get("category") in ["SC", "ST", "OBC"]:
        final_score += 0.09

    qual_adjust = compare_qualification_with_llm(user['qualification'], internship.get('qualification', ''))
    final_score += qual_adjust

    eligible = final_score >= threshold
    reason = f"Base={round(base_score,2)}, Adj={round(qual_adjust,2)}, Final={round(final_score,2)}."
    return eligible, round(final_score, 2), reason


# ----------------- EXTRAS -----------------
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
                results = search_internships(role, collection_name, top_k=top_k)
                extras.extend(results)
            break

    return extras


def generate_llm_answer(user, results_with_eval, extra_results):
    structured_text = "\n".join(
        f"""
Company: {r['company_name']}
Role: {r['role']}
Location: {r['location']}
Eligibility: {"✅ Eligible" if e else "❌ Not Eligible"} (score={s})
Reason: {reason}
"""
        for r, (e, s, reason) in results_with_eval
    )

    if extra_results:
        extra_text = "\n".join(
            f"{r['company_name']} - {r['role']} in {r['location']}"
            for r in extra_results
        )
    else:
        extra_text = "None"

    system_prompt = """You are a helpful career counselor AI assistant named InterGenie. 
Your job is to review internship matches and give short guidance to the student under 100 words.
Always try to give different internship but prioritize the role and dont go out of context.
Give internship even user just ask web development or something related to internship roles.
"""

    user_prompt = f"""
User profile: {user}

Main internship results:
{structured_text}

Extra related opportunities:
{extra_text}

Give a 4-6 sentence summary:
1. Which roles are best fits
2. Any related fields worth exploring
3. Short motivational advice
"""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": user_prompt}],
        temperature=0.7
    )

    return response.choices[0].message.content.strip()


def load_city(city: str):
    collection_name = f"{city.lower()}_internship"
    is_new = create_collection_if_needed(collection_name)

    if is_new:
        rows = fetch_internships_by_location(city)
        if rows:
            embed_and_store(rows, collection_name)
            print(f"✅ Stored {len(rows)} {city} internships in Qdrant.")
        else:
            print(f"❌ No internships available for {city}.")
            return None

    print(f"\n✅ Ready! You can now ask about roles in {city}.\n")
    return collection_name


# ----------------- QUERY ROUTER -----------------
def route_query(query: str) -> str:
    # ✅ Hard-coded role/skill keywords for internship detection
    role_keywords = ["developer", "development", "engineer", "engineering", "internship",
        "ai", "ml", "data", "science", "scientist", "analytics", "analyst",
        "marketing", "design", "designer", "graphic", "research", "researcher",
        "management", "manager", "consulting", "finance", "accounting",
        "content", "writer", "writing", "editor", "sales", "product","machine learning"]

    query_lower = query.lower().strip()

    # ✅ If user types just a role/skill → normalize to internship
    if any(word in query_lower for word in role_keywords) and "internship" not in query_lower:
        return "internship"

    # Otherwise, ask LLM to classify
    routing_prompt = f"""
    Decide if this user query is about internships/career matching 
    or if it is general conversation.

    Query: "{query}"

    Respond with only one word: "internship" or "general".
    """
    routing_response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": "You are a strict router helps in identifying the query of the user."},
                  {"role": "user", "content": routing_prompt}],
        temperature=0
    )
    return routing_response.choices[0].message.content.strip().lower()


# ----------------- MAIN -----------------
if __name__ == "__main__":
    all_cities = get_all_cities()
    assigned_count = {}

    city = input("\n🌍 Enter the city for internships: ").strip()
    qualification = input("🎓 Enter your qualification: ").strip()
    skills = input("💡 Enter your skills: ").strip()
    rural = input("🏡 Are you from a rural/aspirational district? (yes/no): ").strip().lower() == "yes"
    category = input("👥 Enter your category (GEN/SC/ST/OBC): ").strip().upper()

    user = {
        "qualification": qualification,
        "skills": skills,
        "rural": rural,
        "category": category
    }

    collection_name = load_city(city)
    if not collection_name:
        exit()

    while True:
        query = input("\n🎯 Enter your query (role), or type 'change city' / 'exit': ").strip()

        if query.lower() in ["exit", "quit"]:
            break

        if query.lower() == "change city":
            new_city = input("\n🌍 Enter the new city: ").strip()
            qualification = input("🎓 Enter your qualification: ").strip()
            skills = input("💡 Enter your skills: ").strip()
            rural = input("🏡 Are you from a rural/aspirational district? (yes/no): ").strip().lower() == "yes"
            category = input("👥 Enter your category (GEN/SC/ST/OBC): ").strip().upper()
            user = {
                "qualification": qualification,
                "skills": skills,
                "rural": rural,
                "category": category
            }
            collection_name = load_city(new_city)
            if not collection_name:
                continue
            city = new_city
            assigned_count = {}
            continue

        # ----------------- ROUTE QUERY -----------------
        route = route_query(query)
        if route == "general":
            system_prompt = """You are InterGenie, a helpful internship assistant. 
If the user asks something outside internships, politely say you are here only to help them find internships."""
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "system", "content": system_prompt},
                          {"role": "user", "content": query}],
                temperature=0.7
            )
            print("\n🤖", response.choices[0].message.content.strip())
            continue

        # ----------------- INTERNSHIP PIPELINE -----------------
        candidates = search_internships(query, collection_name, top_k=30, diversify_k=20)
        results = filter_with_llm(query, candidates, final_count=6)

        if not results:
            print("❌ No internships found.")
            continue

        results_with_eval = []
        for r in results:
            eligible, score, reason = check_eligibility(user, r, assigned_count)
            eligibility_text = "✅ Eligible" if eligible else "❌ Not Eligible"
            print(f"""
Company: {r['company_name']}
Role: {r['role']}
Location: {r['location']}
Stipend: {r['stipend']}
Duration: {r['duration']}
Skills Required: {r['skills_required']}
Qualification Required: {r['qualification']}
Eligibility: {eligibility_text} (score={score})
Reason: {reason}
""")
            results_with_eval.append((r, (eligible, score, reason)))

        extra_results = cross_recommendations(query, collection_name, top_k=2)
        if extra_results:
            print("\n✨ You may also explore these related internships:\n")
            for r in extra_results:
                print(f"[Extra] {r['company_name']} - {r['role']} in {r['location']}")

        final_answer = generate_llm_answer(user, results_with_eval, extra_results)
        print("\n Advice:\n", final_answer)