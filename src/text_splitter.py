from langchain.text_splitter import RecursiveCharacterTextSplitter

try:
    from .pdf_loader import load_pdf
except ImportError:
    from pdf_loader import load_pdf


def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = index

    return chunks


if __name__ == "__main__":
    docs = load_pdf("data/s.pdf")
    chunks = split_documents(docs)

    print(f"Loaded pages: {len(docs)}")
    print(f"Created chunks: {len(chunks)}")
    print(chunks[0].page_content[:500])

