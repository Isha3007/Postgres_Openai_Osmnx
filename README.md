# OpenAI + OSMnx + PostgreSQL (pgvector)

A location-based Question Answering (Q&A) system that:

- Extracts real-world amenity data using OSMnx
- Stores structured data in PostgreSQL
- Stores embeddings using pgvector
- Uses OpenAI for semantic search and natural language responses


---

## Project Overview

This system performs the following steps:

1. Extracts amenity data from OpenStreetMap using OSMnx
2. Stores amenity information in PostgreSQL
3. Generates embeddings using OpenAI
4. Stores embeddings in pgvector
5. Performs semantic similarity search
6. Uses OpenAI to answer user questions based on retrieved context

---

## 🛠️ Tech Stack

- Python
- OSMnx
- PostgreSQL
- pgvector
- OpenAI API
- psycopg2

---


### Clone the Repository

```bash
git clone https://github.com/Isha3007/Postgres_Openai_Osmnx.git
cd Postgres_Openai_Osmnx
```
---

### Install Dependencies

```bash
pip install -r requirements.txt
```
### Setup PostgreSQL + pgvector

Inside PostgreSQL:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

### Set Environment Variables

Create a `.env` file (DO NOT push this to GitHub):

```
OPENAI_API_KEY=your_openai_api_key
DB_HOST=localhost
DB_NAME=your_database
DB_USER=postgres
DB_PASSWORD=your_password
```

