import os
import time
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

start = time.time()

# STEP 1: Read PDF files
docs = []

for file in os.listdir("pdfs"):
    if file.endswith(".pdf"):

        reader = PdfReader(os.path.join("pdfs", file))

        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""

            if text.strip():
                docs.append(Document(
                    page_content=text,
                    metadata={
                        "source": file,
                        "page": i + 1
                    }
                ))

print("Pages loaded:", len(docs))

# STEP 2: Split documents
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(docs)

print("Total chunks:", len(chunks))

# STEP 3: Embeddings
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# STEP 4: Create database
db = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

# STEP 5: Save in batches
batch_size = 50

for i in range(0, len(chunks), batch_size):
    db.add_documents(chunks[i:i + batch_size])
    print("Saved:", min(i + batch_size, len(chunks)))

print("Database created successfully!")
print("Total database chunks:", db._collection.count())

print("Time taken:", round(time.time() - start), "seconds")

