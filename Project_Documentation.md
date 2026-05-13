# Project Documentation: RAG-Based Customer Service Chatbot

## 1. Overview of System Architecture
This project implements a Retrieval-Augmented Generation (RAG) pipeline to build a smart customer support chatbot. The architecture is designed to provide highly accurate, domain-specific answers without hallucination.

**Architecture Flow:**
1. **User Interface (UI):** Built using Streamlit, providing an interactive, multi-page web application.
2. **User Query:** The user inputs a question via the chat interface.
3. **Embedding Generation:** The query is passed to an open-source sentence transformer model to generate a vector representation.
4. **Vector Retrieval:** The vector query is matched against a local ChromaDB vector store containing pre-embedded knowledge base chunks. The top $k=2$ most relevant document chunks are retrieved.
5. **Prompt Engineering:** A strict context-bound prompt is constructed combining the user's query and the retrieved documents.
6. **LLM Generation:** Google's Gemini 2.5 Flash processes the prompt and generates a natural language response.
7. **Response Delivery:** The response, along with performance latency, is displayed to the user in the Streamlit UI.

## 2. Model and Data Explanation

### Data Pipeline
- **Dataset:** `customersupportkb.txt` containing company FAQs, return policies, contact details, and troubleshooting steps.
- **Preprocessing:** The text is loaded and split into smaller segments using LangChain's `RecursiveCharacterTextSplitter`. 
  - **Chunk Size:** 500 characters
  - **Chunk Overlap:** 50 characters (ensures contextual continuity between chunks).

### Models Used
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`
  - *Why this model?* It is lightweight, fast, and optimized for semantic search on CPU, making it perfect for generating dense vectors for FAQ matching.
- **Large Language Model (LLM):** `gemini-2.5-flash`
  - *Why this model?* It offers extremely low-latency generation and strong adherence to context, which is crucial for customer support where fabricating data (hallucinations) must be strictly avoided.

## 3. Deployment and Usage Guide

### Prerequisites
- Python 3.9+
- A valid Google Gemini API Key.
- (Optional) HuggingFace account for accessing open-source embedding models.

### Installation Steps
1. Clone or download the project files into a single directory. Ensure you have the following structure:
   ```text
   📁 Project_Folder/
   ├── app.py
   ├── .env
   ├── customersupportkb.txt
   └── 📁 chromadb/ (Generated after running the notebook)
   ```
2. Open a terminal in the project directory.
3. Install the required Python packages:
   ```bash
   pip install streamlit python-dotenv langchain-google-genai langchain-community sentence-transformers chromadb
   ```
4. Configure your environment variables:
   - Open the `.env` file.
   - Replace `"your_google_gemini_api_key_here"` with your actual Gemini API key.

### Running the Application
1. In your terminal, execute the following command:
   ```bash
   streamlit run app.py
   ```
2. A browser window will automatically open at `http://localhost:8501`.

### Usage Guide
- **Chatbot Page:** Type customer service queries (e.g., "I received a damaged item, what do I do?") into the chat box. The bot will retrieve the relevant policy and provide a resolution with links.
- **Project Pipeline Page:** Navigate using the sidebar to view a summary of how the application processes queries.
- **Evaluation Report Page:** Check the real-time latency and estimated accuracy metrics of the chatbot's performance.
