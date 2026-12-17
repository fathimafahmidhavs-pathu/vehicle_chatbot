import csv
import re
from functools import lru_cache
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from httpx import HTTPError
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ollama import ResponseError


BASE_DIR = Path(__file__).resolve().parent
MAX_MESSAGE_LENGTH = 2000
MAX_HISTORY_MESSAGES = 10
RECORD_ID_PATTERN = re.compile(r"\bRN-\d{4}\b", re.IGNORECASE)
TWO_WHEELER_PATTERN = re.compile(r"\b(?:2|two)[ -]?wheelers?\b", re.IGNORECASE)
ALL_VEHICLES_PATTERN = re.compile(
    r"\b(?:all|every|each|50)\b.{0,30}\bvehicles?\b"
    r"|\bvehicles?\b.{0,30}\b(?:all|every|each|50)\b",
    re.IGNORECASE,
)
REFERENTIAL_QUERY_PATTERN = re.compile(
    r"\b(?:show|list|display)\s+(?:that|it|them|those)\b",
    re.IGNORECASE,
)

PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful RoadNova vehicle company assistant.
Answer questions about two-wheelers, three-wheelers, four-wheelers,
customers, models, prices, mileage, fuel, registration, warranty, and vehicle status.
Also answer using the fictional insurance, service, odometer, and vehicle-condition
fields in the dataset. Customer medical profiles are not part of this dataset.
Use recent conversation only to understand follow-up questions. Answer only using
the provided context. If the context does not contain the answer, say that you
don't know. Do not guess. Be concise: answer only what was asked, do not add
unrequested record fields, and give full details only when explicitly requested.

Recent conversation:
{history}

Context:
{context}

Question:
{question}

Answer:"""
)


@lru_cache(maxsize=1)
def get_vehicle_records() -> tuple[dict[str, str], ...]:
    with (BASE_DIR / "dataset_index.csv").open(
        encoding="utf-8", newline=""
    ) as dataset_file:
        return tuple(csv.DictReader(dataset_file))


def format_vehicle_record(record: dict[str, str]) -> str:
    return (
        f"{record['Record ID']} — {record['Vehicle Model']} "
        f"({record['Vehicle Category']}, {record['Body Type']})\n"
        f"Registration: {record['Registration No.']} · Customer: {record['Customer']} · "
        f"Location: {record['Area']}, {record['City']}\n"
        f"Purchase date: {record['Purchase Date']} · Fuel: {record['Fuel Type']} · "
        f"Engine: {record['Engine Capacity (cc)']} cc · "
        f"Mileage/range: {record['Mileage / Range']}\n"
        f"Price: INR {record['Selling Price (INR)']} · "
        f"Status: {record['Vehicle Status']} · Warranty: {record['Warranty']}\n"
        f"Condition: {record['Vehicle Condition']} · "
        f"Odometer: {record['Odometer (km)']} km · "
        f"Last service: {record['Last Service Date']} · "
        f"Next service due: {record['Next Service Due']}\n"
        f"Vehicle insurance (fictional): {record['Vehicle Insurance Type']} · "
        f"{record['Vehicle Insurance Status']} · "
        f"valid to {record['Vehicle Insurance End Date']}\n"
        f"Health insurance policy (fictional, no medical profile): "
        f"{record['Health Insurance Type']} · {record['Health Insurance Status']} · "
        f"valid to {record['Health Insurance End Date']}"
    )


def answer_vehicle_field(record: dict[str, str], question: str) -> str:
    query = question.casefold()
    if "health insurance" in query:
        label = "Health insurance"
        prefix = "Health Insurance"
    elif "insurance" in query or "policy" in query:
        label = "Vehicle insurance"
        prefix = "Vehicle Insurance"
    else:
        label = ""
        prefix = ""

    if prefix:
        if any(word in query for word in ("status", "active", "expired")):
            return f"{label} status: {record[f'{prefix} Status']}."
        if any(word in query for word in ("premium", "cost", "price", "how much")):
            return f"{label} premium: INR {record[f'{prefix} Premium (INR)']}."
        if "number" in query or "policy no" in query:
            return f"{label} policy number: {record[f'{prefix} Policy No.']}."
        if any(word in query for word in ("expiry", "expires", "end date", "valid until")):
            return (
                f"{label} coverage ends {record[f'{prefix} End Date']} "
                f"({record[f'{prefix} Status'].lower()})."
            )
        return (
            f"{label}: {record[f'{prefix} Type']} cover, "
            f"{record[f'{prefix} Status'].lower()}, "
            f"valid to {record[f'{prefix} End Date']}."
        )

    if "warranty" in query:
        return f"Warranty: {record['Warranty']}."
    if "condition" in query or "vehicle health" in query:
        return f"Vehicle condition: {record['Vehicle Condition']}."
    if "odometer" in query or "distance driven" in query:
        return f"Odometer: {record['Odometer (km)']} km."
    if "next service" in query or "service due" in query:
        return f"Next service due: {record['Next Service Due']}."
    if "last service" in query:
        return f"Last service: {record['Last Service Date']}."
    if "service" in query:
        return (
            f"Last service: {record['Last Service Date']}; "
            f"next service due: {record['Next Service Due']}."
        )
    if "status" in query:
        return f"Vehicle status: {record['Vehicle Status']}."
    if "registration" in query or "plate" in query:
        return f"Registration: {record['Registration No.']}."
    if "mileage" in query or "range" in query:
        return f"Mileage/range: {record['Mileage / Range']}."
    if any(word in query for word in ("fuel", "electric", "petrol", "diesel", "cng")):
        return f"Fuel type: {record['Fuel Type']}."
    if "engine" in query:
        return f"Engine capacity: {record['Engine Capacity (cc)']} cc."
    if any(word in query for word in ("price", "cost", "value", "how much")):
        return f"Selling price: INR {record['Selling Price (INR)']}."
    if "purchase" in query or "bought" in query:
        return f"Purchase date: {record['Purchase Date']}."
    if any(word in query for word in ("customer", "owner", "who")):
        return f"Customer: {record['Customer']}."
    if any(word in query for word in ("city", "location", "where")):
        return f"Location: {record['Area']}, {record['City']}."
    if "model" in query or "which vehicle" in query:
        return (
            f"Model: {record['Vehicle Model']} "
            f"({record['Vehicle Category']}, {record['Body Type']})."
        )
    if "details" in query or "full information" in query or "complete information" in query:
        return format_vehicle_record(record)

    return (
        f"{record['Record ID']} is a {record['Vehicle Model']} "
        f"({record['Vehicle Category']}); status: {record['Vehicle Status']}."
    )


@lru_cache(maxsize=1)
def get_chat_components() -> tuple[BaseRetriever, Runnable[dict[str, str], str]]:
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    database = Chroma(
        persist_directory=str(BASE_DIR / "chroma_db"),
        embedding_function=embeddings,
    )
    retriever = database.as_retriever(search_kwargs={"k": 4})
    chain = PROMPT | ChatOllama(model="llama3.2", temperature=0) | StrOutputParser()
    return retriever, chain


def answer_from_dataset(
    question: str, history: list[dict[str, str]]
) -> dict[str, object] | None:
    records = get_vehicle_records()
    previous_user_question = next(
        (entry["content"] for entry in reversed(history) if entry["role"] == "user"),
        "",
    )
    contextual_question = question
    if REFERENTIAL_QUERY_PATTERN.search(question) and previous_user_question:
        contextual_question = f"{previous_user_question} {question}"

    record_id = RECORD_ID_PATTERN.search(question)
    if not record_id:
        for entry in reversed(history):
            if entry["role"] == "user":
                record_id = RECORD_ID_PATTERN.search(entry["content"])
                if record_id:
                    break
    if record_id:
        target = record_id.group().upper()
        record = next((item for item in records if item["Record ID"] == target), None)
        answer = (
            answer_vehicle_field(record, question)
            if record
            else f"I couldn't find a vehicle with record ID {target}."
        )
        return {"answer": answer, "sources": [{"name": "dataset_index.csv"}]}

    if ALL_VEHICLES_PATTERN.search(contextual_question):
        short_status = {
            "Active": "Active",
            "Pending Delivery": "Pending",
            "In Service": "Service",
            "Maintenance Due": "Due",
        }
        vehicles = [
            f"{item['Record ID']} | {item['Vehicle Model']} | "
            f"{item['Vehicle Category'].replace('-Wheeler', 'W')} | "
            f"{short_status[item['Vehicle Status']]}"
            for item in records
        ]
        return {
            "answer": "50 vehicles (ID | model | type | status):\n" + "\n".join(vehicles),
            "sources": [{"name": "dataset_index.csv"}],
        }

    if TWO_WHEELER_PATTERN.search(contextual_question):
        vehicles = [
            record
            for record in records
            if record["Vehicle Category"] == "2-Wheeler"
        ]
        if any(
            word in contextual_question.casefold()
            for word in ("list", "all", "show", "records")
        ):
            answer = "\n".join(
                f"{item['Record ID']} · {item['Vehicle Model']} · {item['Vehicle Status']}"
                for item in vehicles
            )
        else:
            answer = f"There are {len(vehicles)} two-wheelers."
        return {"answer": answer, "sources": [{"name": "dataset_index.csv"}]}

    if "details" in question.casefold():
        return {
            "answer": "Which vehicle do you mean? Send its record ID, such as RN-0001.",
            "sources": [],
        }

    return None


def answer_question(
    question: str, history: list[dict[str, str]]
) -> dict[str, object]:
    dataset_answer = answer_from_dataset(question, history)
    if dataset_answer is not None:
        return dataset_answer

    history_text = "\n".join(
        f"{entry['role'].title()}: {entry['content'][:500]}"
        for entry in history[-MAX_HISTORY_MESSAGES:]
    )
    retrieval_query = (
        f"{history_text}\nCurrent question: {question}"
        if history_text
        else question
    )
    retriever, chain = get_chat_components()
    documents = retriever.invoke(retrieval_query)
    context = "\n\n".join(document.page_content for document in documents)
    answer = chain.invoke(
        {"context": context, "history": history_text, "question": question}
    )
    sources = [
        {
            "name": document.metadata.get("source", "Vehicle record"),
            "page": document.metadata.get("page"),
        }
        for document in documents
    ]
    return {"answer": answer, "sources": sources}


def create_app() -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/api/chat")
    def chat():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Send a JSON object with a message."), 400

        message = payload.get("message")
        if not isinstance(message, str) or not message.strip():
            return jsonify(error="Please enter a message before sending."), 400
        if len(message) > MAX_MESSAGE_LENGTH:
            return jsonify(
                error=f"Messages must be {MAX_MESSAGE_LENGTH} characters or fewer."
            ), 400

        raw_history = payload.get("history", [])
        if not isinstance(raw_history, list) or len(raw_history) > MAX_HISTORY_MESSAGES:
            return jsonify(
                error=f"Conversation history must contain at most "
                f"{MAX_HISTORY_MESSAGES} messages."
            ), 400

        history: list[dict[str, str]] = []
        for entry in raw_history:
            if not isinstance(entry, dict):
                return jsonify(error="Each history entry must be an object."), 400
            role = entry.get("role")
            content = entry.get("content")
            if role not in {"user", "assistant"}:
                return jsonify(error="History roles must be user or assistant."), 400
            if not isinstance(content, str) or len(content) > MAX_MESSAGE_LENGTH:
                return jsonify(
                    error=f"History messages must be strings of at most "
                    f"{MAX_MESSAGE_LENGTH} characters."
                ), 400
            history.append({"role": role, "content": content})

        try:
            result = answer_question(message.strip(), history)
        except (HTTPError, ResponseError):
            app.logger.exception("Vehicle assistant request failed")
            return jsonify(
                error="The assistant could not respond. Check that Ollama is running "
                "and the required models are available."
            ), 502

        return jsonify(result)

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=False)
