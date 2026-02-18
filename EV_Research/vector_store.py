"""
Vector store operations using Qdrant
"""

from typing import List, Dict
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
import settings
import uuid


class VectorStore:
    """Manages vector storage operations with Qdrant"""
    
    def __init__(self):
        # Initialize Qdrant client
        if settings.QDRANT_USE_MEMORY:
            self.client = QdrantClient(":memory:")
            self.using_memory = True
        else:
            try:
                self.client = QdrantClient(
                    host=settings.QDRANT_HOST,
                    port=settings.QDRANT_PORT
                )
                # Force an early connection check so Streamlit fails fast with a clear fallback
                self.client.get_collections()
                self.using_memory = False
            except Exception:
                self.client = QdrantClient(":memory:")
                self.using_memory = True
        
        # Initialize embedding model
        self.embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)
        
        # Create collection if it doesn't exist
        self._initialize_collection()
    
    def _initialize_collection(self):
        """Create Qdrant collection if it doesn't exist"""
        collections = self.client.get_collections().collections
        collection_names = [collection.name for collection in collections]
        
        if settings.COLLECTION_NAME not in collection_names:
            # Get embedding dimension
            test_embedding = self.embedding_model.encode("test")
            embedding_dim = len(test_embedding)
            
            self.client.create_collection(
                collection_name=settings.COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=embedding_dim,
                    distance=Distance.COSINE
                )
            )
    
    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for text"""
        embedding = self.embedding_model.encode(text)
        return embedding.tolist()
    
    def add_documents(self, chunks: List[Dict]) -> int:
        """Add document chunks to vector store"""
        points = []
        
        for chunk in chunks:
            # Generate embedding
            embedding = self.generate_embedding(chunk['text'])
            
            # Create point
            point = PointStruct(
                id=str(uuid.uuid4()),
                vector=embedding,
                payload={
                    'text': chunk['text'],
                    'metadata': chunk.get('metadata', {})
                }
            )
            points.append(point)
        
        # Upload points to Qdrant
        self.client.upsert(
            collection_name=settings.COLLECTION_NAME,
            points=points
        )
        
        return len(points)
    
    def search(self, query: str, top_k: int = settings.TOP_K_RESULTS) -> List[Dict]:
        """Search for similar documents"""
        # Generate query embedding
        query_embedding = self.generate_embedding(query)
        
        # Search in Qdrant
        try:
            search_results = self.client.query_points(
                collection_name=settings.COLLECTION_NAME,
                query=query_embedding,
                limit=top_k
            ).points
        except AttributeError:
            search_results = self.client.search(
                collection_name=settings.COLLECTION_NAME,
                query_vector=query_embedding,
                limit=top_k
            )
        
        # Format results
        results = []
        for result in search_results:
            results.append({
                'text': result.payload['text'],
                'metadata': result.payload.get('metadata', {}),
                'score': result.score
            })
        
        return results
    
    def get_collection_info(self) -> Dict:
        """Get information about the collection"""
        try:
            collection_info = self.client.get_collection(settings.COLLECTION_NAME)
            return {
                'name': settings.COLLECTION_NAME,
                'vectors_count': collection_info.vectors_count,
                'points_count': collection_info.points_count
            }
        except Exception as e:
            return {
                'name': settings.COLLECTION_NAME,
                'error': str(e)
            }
    
    def delete_collection(self):
        """Delete the collection"""
        self.client.delete_collection(settings.COLLECTION_NAME)
        self._initialize_collection()
