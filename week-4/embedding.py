import vertexai
from vertexai.preview.language_models import TextEmbeddingModel


def text_embedding(prompt: str):
    # Initialize Vertex AI
    vertexai.init()

    # Load the embedding model
    model = TextEmbeddingModel.from_pretrained("text-embedding-005")
    
    # Generate the embedding
    embedding = model.get_embeddings([prompt])

    # convert to list
    #embedding_list = list(embedding)

    # Extract the embedding vector
    embedding_vector = embedding[0].values

    # Print the embedding vector
    print("Embedding Vector length:", len(embedding_vector))
    
    # return the embedding vector
    return embedding_vector
# test the function
text_embedding("Natural language processing enables machines to understand text.")


"""I used Vertex AI’s pre-trained text-embedding-005 model to convert input text into a fixed-length numerical vector. I validated the embedding by printing its dimensionality, which was 768."""