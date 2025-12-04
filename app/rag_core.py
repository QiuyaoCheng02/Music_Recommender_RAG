import os
import pandas as pd
from langchain_community.llms import Ollama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.docstore.document import Document

class MusicRAG:
    def __init__(self, song_data: pd.DataFrame):
        self.song_data = song_data
        self.vector_store_path = "chroma_db"
        
        # 1. Initialize Embeddings (Local)
        print("⏳ Initializing Embeddings (sentence-transformers)...")
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        # 2. Initialize Vector Store
        # Check if vector store already exists to avoid re-ingesting every time
        # For simplicity in this demo, we might re-ingest or check persistence
        self.vector_store = Chroma(
            collection_name="music_collection",
            embedding_function=self.embeddings,
            persist_directory=self.vector_store_path
        )
        
        # 3. Initialize LLM (Ollama)
        print("⏳ Initializing LLM (Ollama - llama3)...")
        self.llm = Ollama(model="llama3")
        
        # 4. Ingest Data if empty
        if self.vector_store._collection.count() == 0:
            self.ingest_data()
            
        # 5. Setup Chain
        self.qa_chain = self._setup_chain()
        print("✅ MusicRAG Initialized!")

    def ingest_data(self):
        print("⏳ Ingesting data into Vector Store...")
        documents = []
        
        # Convert each song into a text document
        for _, row in self.song_data.iterrows():
            # Create a descriptive text for the song
            content = f"Song: {row['track_name']}\nArtist: {row['track_artist']}\n"
            
            if 'playlist_genre' in row:
                content += f"Genre: {row['playlist_genre']}\n"
            if 'playlist_subgenre' in row:
                content += f"Sub-Genre: {row['playlist_subgenre']}\n"
            
            content += f"Popularity: {row['track_popularity']}\n"
            
            # Add some audio features if available (optional, for more context)
            # content += f"Danceability: {row.get('danceability', 'N/A')}, Energy: {row.get('energy', 'N/A')}\n"
            
            metadata = {
                "track_id": row['track_id'],
                "track_name": row['track_name'],
                "track_artist": row['track_artist'],
                "playlist_genre": row.get('playlist_genre', 'Unknown')
            }
            
            documents.append(Document(page_content=content, metadata=metadata))
            
        # Add to vector store (in batches if needed, but Chroma handles it well)
        self.vector_store.add_documents(documents)
        print(f"✅ Ingested {len(documents)} songs.")

    def _setup_chain(self):
        template = """Use the following pieces of context (music data) to answer the question at the end. 
        If you don't know the answer, just say that you don't know, don't try to make up an answer.
        
        Context:
        {context}
        
        Question: {question}
        
        Helpful Answer:"""
        
        QA_CHAIN_PROMPT = PromptTemplate.from_template(template)
        
        return RetrievalQA.from_chain_type(
            self.llm,
            retriever=self.vector_store.as_retriever(search_kwargs={"k": 5}),
            chain_type_kwargs={"prompt": QA_CHAIN_PROMPT},
            return_source_documents=True
        )

    def chat(self, query: str):
        try:
            result = self.qa_chain.invoke({"query": query})
            
            # Extract source songs
            source_songs = []
            seen_ids = set()
            
            if 'source_documents' in result:
                for doc in result['source_documents']:
                    meta = doc.metadata
                    track_id = meta.get('track_id')
                    
                    if track_id and track_id not in seen_ids:
                        seen_ids.add(track_id)
                        source_songs.append({
                            "track_name": meta.get('track_name', 'Unknown'),
                            "track_artist": meta.get('track_artist', 'Unknown'),
                            "track_id": track_id,
                            "track_id": track_id,
                            "similarity": 0.0, # Placeholder
                            "genre": meta.get('playlist_genre', 'Unknown'),
                            "track_popularity": 0 # Placeholder
                        })
            
            return {
                "answer": result['result'],
                "source_songs": source_songs
            }
        except Exception as e:
            return {
                "answer": f"Error processing query: {str(e)}",
                "source_songs": []
            }
