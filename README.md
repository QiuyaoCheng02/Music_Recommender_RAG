# Music Popularity Prediction & Recommendation System

A full-stack application that predicts the popularity tier of a song based on its audio features, recommends similar songs using high-performance vector search (FAISS), and includes an AI Chat Assistant (RAG) for interactive music discovery.

## Tech Stack

- **Backend**: FastAPI (Python)
- **Frontend**: React.js
- **Database**: PostgreSQL
- **ML Models**: Scikit-learn (RandomForest), XGBoost
- **Vector Search**: FAISS (Facebook AI Similarity Search)
- **RAG & LLM**: LangChain, ChromaDB, Ollama (Llama 3)
- **Data Processing**: Pandas, NumPy

## Prerequisites

- Python 3.8+
- Node.js & npm
- PostgreSQL installed and running
- **Ollama** installed (for the AI Chat feature) - [Download here](https://ollama.com/)

## Installation & Setup

### 1. Database Setup

Ensure PostgreSQL is running and create a database named `music_db`.

```bash
createdb music_db
```

*Note: If your database credentials differ from `postgres:postgres@localhost:5432`, update `app/database.py`.*

### 2. LLM Setup (Ollama)

Install Ollama and pull the Llama 3 model:

```bash
ollama pull llama3
```

### 3. Backend Setup

Navigate to the project root directory:

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Start the API server
uvicorn app.main:app --reload
```

The backend will start at `http://127.0.0.1:8000`. API docs are available at `http://127.0.0.1:8000/docs`.

*Note: On the first run, the system will ingest song data into the vector database. This may take a minute.*

### 4. Frontend Setup

Open a new terminal and navigate to the frontend directory:

```bash
cd music-popularity

# Install dependencies
npm install

# Start the React app
npm start
```

The application will open at `http://localhost:3000`.

## Usage

1.  **Popularity Prediction**: Enter song features (Danceability, Energy, etc.) in the left panel to predict its popularity tier.
2.  **Song Recommendation**: Enter a song name (e.g., "Dance Monkey") in the right panel.
    *   The system uses **FAISS** to instantly find similar songs based on audio features.
    *   It displays the **matched input song** and **5 recommendations** with Spotify previews.
3.  **AI Chat Assistant**: Click the chat bubble in the bottom right.
    *   Ask questions like *"Suggest some energetic workout songs"* or *"Find me sad songs for a rainy day"*.
    *   The AI (Llama 3) analyzes audio features (Energy, Tempo, Valence) to provide personalized recommendations with explanations.

## Project Structure

- `app/`: FastAPI application code.
    - `main.py`: API endpoints and app initialization.
    - `recommender_core.py`: FAISS-based recommendation logic.
    - `rag_core.py`: RAG implementation with LangChain and ChromaDB.
    - `database.py`: Database configuration.
    - `schemas.py`: Pydantic models.
- `models/`: Trained ML models (`.pkl`) and FAISS index (`.index`).
- `notebooks/`: Jupyter notebooks and training scripts (`train.py`).
- `music-popularity/`: React frontend source code.
- `data/`: Dataset files.
