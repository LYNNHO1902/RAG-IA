# FitCoach – Retrieval-Augmented Generation (RAG) Fitness Assistant

## Overview

FitCoach is an AI-powered conversational assistant designed to answer fitness and resistance training questions using scientific documents as its knowledge source.

The project implements a **Retrieval-Augmented Generation (RAG)** architecture, combining semantic document retrieval with a Large Language Model (LLM).

Rather than relying exclusively on the model's internal knowledge, FitCoach retrieves relevant passages from a curated scientific document collection and provides them as context to the language model before generating an answer.

This approach aims to improve factual grounding, contextual relevance, and transparency.

## Objectives

- Build an end-to-end RAG application.
- Process and index scientific PDF documents.
- Transform document passages into vector representations.
- Retrieve relevant information using semantic similarity.
- Integrate an LLM through the Groq API.
- Generate context-aware answers based on retrieved evidence.
- Provide a conversational interface through Streamlit.
- Containerize the application with Docker.

## System Architecture

The application follows a standard Retrieval-Augmented Generation pipeline.

### 1. Document Ingestion

Scientific PDF documents are loaded and processed to extract their textual content.

The ingestion pipeline prepares the extracted content for indexing.

### 2. Text Chunking

Documents are divided into smaller text segments called chunks.

Chunking allows the retrieval system to identify relevant passages instead of processing entire documents for every question.

Metadata is associated with the extracted content to preserve document context and facilitate source identification.

### 3. Embedding Generation

Each chunk is transformed into a numerical vector representation using an embedding model.

These vectors capture semantic information and allow the retrieval system to compare user questions with document passages.

### 4. Vector Database – ChromaDB

The generated embeddings are stored in **ChromaDB**.

ChromaDB provides persistent vector storage and similarity search capabilities.

The vector database enables the application to retrieve relevant scientific passages based on the semantic content of a user query.

### 5. Semantic Retrieval

When a user submits a question:

1. The question is transformed into an embedding.
2. The vector database searches for semantically similar document chunks.
3. The most relevant passages are retrieved.
4. The retrieved context is prepared for the language model.

### 6. LLM Integration – Groq API

The retrieved passages are combined with the user's question and sent to a language model through the Groq API.

The LLM uses this context to generate a natural-language response.

This architecture separates information retrieval from answer generation, allowing the system to ground its responses in the indexed scientific documentation.

### 7. Answer Generation

The final response is generated using the question and retrieved context.

The goal is to provide answers that remain consistent with the available documentation and make the underlying sources traceable.

## RAG Workflow

```text
                 SCIENTIFIC PDF DOCUMENTS
                            |
                            v
                    Document Extraction
                            |
                            v
                       Text Chunking
                            |
                            v
                    Embedding Generation
                            |
                            v
                       ChromaDB
                    Vector Database
                            |
                            |
USER QUESTION               |
      |                     |
      v                     |
Question Embedding          |
      |                     |
      v                     |
Semantic Retrieval <--------+
      |
      v
Relevant Document Chunks
      |
      v
Prompt Construction
      |
      v
       Groq API
          |
          v
      LLM Generation
          |
          v
   Contextual Answer
          |
          v
     Streamlit UI
```

## Application Interface

The user interacts with FitCoach through a Streamlit interface.

The application is designed to:
- Accept natural-language fitness questions.
- Retrieve relevant information from scientific documents.
- Generate contextual answers through an LLM.
- Present the retrieved information alongside the generated response.

## Technologies

- Python
- LangChain
- ChromaDB
- Embeddings
- Vector Search
- Retrieval-Augmented Generation
- Large Language Models
- Groq API
- Streamlit
- Docker

## Deployment

The application is containerized using Docker to provide a reproducible execution environment.

The containerization workflow simplifies dependency management and application deployment.

The architecture separates the local retrieval infrastructure from the externally hosted LLM inference service accessed through the Groq API.

## Key Engineering Concepts

This project demonstrates practical implementation of several concepts:

- Document processing and ingestion.
- Text chunking and metadata management.
- Embedding-based semantic search.
- Vector database persistence.
- Retrieval-Augmented Generation.
- Prompt construction and context injection.
- External LLM API integration.
- Containerization and application deployment.

## Future Improvements

- Implement systematic retrieval evaluation using Precision@K, Recall@K and MRR.
- Experiment with different embedding models.
- Optimize chunk size and overlap.
- Introduce reranking to improve retrieval relevance.
- Add source-level relevance indicators.
- Implement conversational memory.
- Monitor retrieval quality and response latency.
- Develop a dedicated FastAPI backend to separate the application interface from the RAG processing layer.

