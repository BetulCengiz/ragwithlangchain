# RAG with LangChain and Gradio

This project is a Retrieval-Augmented Generation (RAG) chatbot using LangChain, OpenAI, ChromaDB, and Gradio. It loads PDF documents, splits them into chunks, embeds them, and enables conversational Q&A over the document knowledge.

## Setup

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Add your OpenAI API key to the `.env` file:
   ```
   OPENAI_API_KEY = "sk-..."
   ```
5. Place your PDF documents in the `data/` directory.

## Usage

1. Run `get_database.py` to process and embed documents:
   ```
   python get_database.py
   ```
2. Start the chatbot UI:
   ```
   python chatbot.py
   ```

## Files

- `chatbot.py`: Gradio chatbot interface.
- `get_database.py`: Loads and embeds PDF documents.
- `.env`: Stores your OpenAI API key.
- `data/`: Place your PDF files here.
- `chroma_db/`: Stores the ChromaDB vector database.

## License

MIT License.
## Requirements
- langchain
- langchain-community
- langchain-openai
- langchain-chroma
- gradio
- python