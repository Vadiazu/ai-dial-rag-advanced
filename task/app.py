from task._constants import API_KEY
from task.chat.chat_completion_client import DialChatCompletionClient
from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.embeddings.text_processor import TextProcessor, SearchMode
from task.models.conversation import Conversation
from task.models.message import Message
from task.models.role import Role


# System prompt: instruct the model how to behave when RAG context is provided
SYSTEM_PROMPT = """
You are a helpful RAG-powered assistant for microwave manual support. When answering the user's question,
use ONLY the information provided in the `RAG Context` section. If the answer cannot be found in the provided
context, respond that you do not know or that you do not have enough information to answer. Be concise and
refer to the context sources when appropriate.
"""

# User prompt template: RAG context and the user question will be inserted here
USER_PROMPT = """
RAG CONTEXT:
{context}

USER QUESTION:
{question}

Answer the question using only the RAG CONTEXT above. If the context doesn't contain enough information, say you don't know.
"""


def _format_context(chunks: list[str]) -> str:
    if not chunks:
        return "(no context found)"
    return "\n\n".join([f"- {c}" for c in chunks])


def run_console_chat():
    """Run simple console-based RAG chat loop."""
    embeddings_client = DialEmbeddingsClient('text-embedding-3-small-1', api_key=API_KEY)
    # NOTE: Replace 'gpt-4o' with the actual chat deployment you have access to
    chat_client = DialChatCompletionClient('gpt-4o', api_key=API_KEY)

    db_config = {
        'host': 'localhost',
        'port': 5433,
        'database': 'vectordb',
        'user': 'postgres',
        'password': 'postgres'
    }

    text_processor = TextProcessor(embeddings_client, db_config=db_config)

    conversation = Conversation()
    # Add system prompt once
    conversation.add_message(Message(Role.SYSTEM, SYSTEM_PROMPT))

    print("RAG console started. Type your question or 'exit' to quit. Use '/ingest <path>' to ingest docs.")

    try:
        while True:
            user_input = input("You: ").strip()
            if not user_input:
                continue

            if user_input.lower() in ("exit", "quit"):
                print("Goodbye!")
                break

            # Ingest command: /ingest <file_path>
            if user_input.startswith("/ingest"):
                parts = user_input.split(maxsplit=1)
                if len(parts) == 2:
                    file_path = parts[1].strip()
                    print(f"Processing file: {file_path}")
                    try:
                        inserted = text_processor.process_text_file(file_path, chunk_size=300, overlap=40, dimensions=1536, truncate=False)
                        print(f"Inserted {inserted} chunks from {file_path}")
                    except Exception as e:
                        print(f"Error during ingestion: {e}")
                else:
                    print("Usage: /ingest <file_path>")
                continue

            # Regular question: search for context and ask model
            context_chunks = text_processor.search(user_input, search_mode=SearchMode.COSINE_DISTANCE, top_k=5, min_score=0.99, dimensions=1536)
            context_text = _format_context(context_chunks)

            prompt_text = USER_PROMPT.format(context=context_text, question=user_input)

            # Append user message to conversation
            conversation.add_message(Message(Role.USER, prompt_text))

            try:
                ai_message = chat_client.get_completion(conversation.get_messages())
                conversation.add_message(ai_message)
                print(f"Assistant: {ai_message.content}")
            except Exception as e:
                print(f"Error getting completion: {e}")

    except KeyboardInterrupt:
        print("\nExiting...")


if __name__ == '__main__':
    run_console_chat()