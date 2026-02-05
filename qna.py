import sys
import psycopg2
from openai import OpenAI
from fastapi import FastAPI
import uvicorn
import os
from dotenv import load_dotenv
# from sentence_transformers import SentenceTransformer

load_dotenv() 
# model = SentenceTransformer("all-MiniLM-L6-v2")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# from groq import Groq
# import os
# client = Groq(api_key=os.getenv("GROQ_API_KEY"))


DB_CONFIG = {
    "host": "localhost",
    "port": 5433,
    "database": "vector_db",
    "user": "postgres",
    "password": "postgres"
}

client = OpenAI(api_key=OPENAI_API_KEY)
app = FastAPI()

def connect_db():
    return psycopg2.connect(**DB_CONFIG)

def get_embedding(text):
    # embedding = model.encode(text).tolist()

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding
    # return embedding



def retrieve_similar(question, top_k=5):
    query_embedding = get_embedding(question)

    conn = connect_db()
    cur = conn.cursor()

    cur.execute("""
        SELECT description
        FROM amenitiespune
        ORDER BY embedding <-> %s::vector
        LIMIT %s;
    """, (query_embedding, top_k))

    results = cur.fetchall()

    cur.close()
    conn.close()

    return [r[0] for r in results]

def answer_question(question):
    context_docs = retrieve_similar(question)
    context = "\n\n".join(context_docs)

    response = client.chat.completions.create(
        model="gpt-4.1-nano",
                messages=[
            {
                "role": "system",
                "content": """You are an Amenity Intelligence Assistant.

    Your task:
    - Answer the question ONLY using the provided amenity data.
    - Do NOT use external knowledge.
    - Do NOT assume missing information.
    - If any "Place Name" is unknown then do not mention it.
    - If the answer is not clearly present in the context, respond with: "Not enough data."

    Answering Rules:
    1. Base every statement strictly on the context.
    2. If multiple amenities match, list them clearly.
    3. If the question requires comparison, explain briefly using context evidence.
    4. Keep answers concise and factual.
    5. Never hallucinate or infer beyond the given data.

    Output Format:
    Answer:
    <direct answer here>

    Evidence:
    <quote or reference snippet from context supporting the answer>
    """
            },
            {
                "role": "user",
                "content": f"""Context:
    {context}

    Question:
    {question}
    """
            }
        ]
    )

    # response = client.chat.completions.create(
    #     model="llama-3.1-8b-instant",
    #     messages=[
    #         {
    #             "role": "system",
    #             "content": """You are an Amenity Intelligence Assistant.

    # Your task:
    # - Answer the question ONLY using the provided amenity data.
    # - Do NOT use external knowledge.
    # - Do NOT assume missing information.
    # - If any "Place Name" is unknown then do not mention it.
    # - If the answer is not clearly present in the context, respond with: "Not enough data."

    # Answering Rules:
    # 1. Base every statement strictly on the context.
    # 2. If multiple amenities match, list them clearly.
    # 3. If the question requires comparison, explain briefly using context evidence.
    # 4. Keep answers concise and factual.
    # 5. Never hallucinate or infer beyond the given data.

    # Output Format:
    # Answer:
    # <direct answer here>

    # Evidence:
    # <quote or reference snippet from context supporting the answer>
    # """
    #         },
    #         {
    #             "role": "user",
    #             "content": f"""Context:
    # {context}

    # Question:
    # {question}
    # """
    #         }
    #     ]
    # )




    return response.choices[0].message.content

@app.get("/ask")
def ask(question: str):
    answer = answer_question(question)
    return {"question": question, "answer": answer}

def terminal_loop():
    print("\nAmenity Q&A Ready.")
    print("Type your question. Type 'exit' to stop.\n")

    while True:
        question = input(">> ")

        if question.lower() in ["exit", "quit", "end"]:
            print("Exiting...")
            break

        answer = answer_question(question)
        print("\nAnswer:", answer, "\n")

if __name__ == "__main__":

    if len(sys.argv) > 1 and sys.argv[1] == "api":
        uvicorn.run(app, host="0.0.0.0", port=8000)
    else:
        terminal_loop()
