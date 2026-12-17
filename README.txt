ROADNOVA MOBILITY — SYNTHETIC VEHICLE DATASET
Contains 50 individual PDF records: 20 two-wheelers, 10 three-wheelers, and 20 four-wheelers.
Also includes dataset_index.csv with all records in tabular form.
All data is fictional and intended for demos, testing, and educational use only.
The CSV also has fictional vehicle and health insurance policy details plus
odometer, service-date, and vehicle-condition fields. Policy and service values
are demo data as of 2026-12-17; no customer medical profiles are included.

VEHICLE CHAT ASSISTANT
Run the web chatbot from this folder with:
    python3 chat.py

Open http://127.0.0.1:5000 in your browser. If port 5000 is already in use,
start it on another port:
    flask --app chat run --host 127.0.0.1 --port 55173

The page sends messages to the Flask POST /api/chat endpoint. Exact vehicle
record IDs and two-wheeler listings are looked up in dataset_index.csv; other
questions use chroma_db and return document sources. The chat transcript stays
in this browser's local storage (up to 40 messages); the latest 10 messages
are sent as context for follow-up questions. It is not stored on the server.
Use New chat to clear the saved conversation.

The app requires Flask, langchain-chroma, langchain-core, langchain-ollama,
and a running Ollama service with the llama3.2 and nomic-embed-text models:
    ollama pull llama3.2
    ollama pull nomic-embed-text
