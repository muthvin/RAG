#Imports

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_document(pdf):
    #load a pdf
    """ 
    Load a PDF and split it into chunks for efficient retrieval.

    :param pdf: PDF file to load
    :return: List of chunks of text
    
    """
    loader = PyPDFLoader(pdf)
    docs = loader.load()

    #Instantiate Text splitter with chunk size of 500 words and overlap
    text_splitter = RecursiveCharacterTextSplitter(chunk_size = 500, chunk_overlap=100)
    #Split the chunks for efficient retrieval
    chunks = text_splitter.split_documents(docs)
    return chunks