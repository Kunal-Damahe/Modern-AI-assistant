from langchain_community.document_loaders import PyPDFLoader


def load_pdf(pdf_path):
    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    return documents


if __name__ == "__main__":
    pdf_path = "data/s.pdf"

    docs = load_pdf(pdf_path)

    print(f"\n Total number of documents: {len(docs)}")

    print(docs[0].page_content[:1000])
