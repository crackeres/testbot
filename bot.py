import os
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    MessageHandler,
    CommandHandler,
    filters,
    ContextTypes
)

from langchain_community.document_loaders import Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

load_dotenv()


def build_qa_chain():
    print("Загружаю документ...")

    loader = Docx2txtLoader("document.docx")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=250,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.split_documents(docs)

    for c in chunks:
        c.page_content = c.page_content.strip()

    print(f"Чанков: {len(chunks)}")

    print("Строю индекс...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)

    llm = ChatGroq(
        api_key=os.environ["GROQ_API_KEY"],
        model_name="llama-3.3-70b-versatile",
        temperature=0
    )

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""Ты извлекаешь информацию из документа.

ПРАВИЛА:
- отвечай ТОЛЬКО текстом из контекста
- если есть список — возвращай список
- не придумывай ничего
- если не найдено — напиши: "В документе нет информации"

КОНТЕКСТ:
{context}

ВОПРОС:
{question}

ОТВЕТ (только выдержки):"""
    )

    return RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(
            search_kwargs={"k": 5}
        ),
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True
    )


qa_chain = build_qa_chain()
print("Бот готов!")


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Привет! Задайте вопрос по документу.")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    question = update.message.text

    await update.message.reply_text("Ищу ответ... ⏳")

    result = qa_chain.invoke({"query": question})

    answer = result["result"]

    if "нет информации" in answer.lower():
        sources = result.get("source_documents", [])

        if sources:
            answer = "\n\n".join(
                doc.page_content[:500] for doc in sources
            )

    await update.message.reply_text(answer)


app = ApplicationBuilder().token(os.environ["TELEGRAM_TOKEN"]).build()

app.add_handler(CommandHandler("start", start))
app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

app.run_polling()