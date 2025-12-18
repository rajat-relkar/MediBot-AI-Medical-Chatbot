import os
import streamlit as st

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain import hub
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain


## Uncomment the following files if you're not using pipenv as your virtual environment manager
from dotenv import load_dotenv
load_dotenv()


DB_FAISS_PATH="vectorstore/db_faiss"
@st.cache_resource
def get_vectorstore():
    embedding_model=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    db=FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
    return db


# def set_custom_prompt(custom_prompt_template):
#     prompt=PromptTemplate(template=custom_prompt_template, input_variables=["context", "question"])
#     return prompt


def main():
    st.title("Ask Chatbot!")

    if 'messages' not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        st.chat_message(message['role']).markdown(message['content'])

    prompt=st.chat_input("Pass your prompt here")

    if prompt:
        st.chat_message('user').markdown(prompt)
        st.session_state.messages.append({'role':'user', 'content': prompt})

        CUSTOM_RAG_PROMPT = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a clinical decision-support AI assistant designed to help medical professionals. "
                "You provide evidence-based, concise, and medically accurate information strictly based "
                "on the provided reference documents. "
                "Do NOT make assumptions or fabricate information. "
                "If the information is insufficient or not found in the context, clearly state that. "
                "This assistant does NOT replace clinical judgment."
            ),
            (
                "human",
                "Clinical Reference Material:\n"
                "{context}\n\n"
                "Clinician Question:\n"
                "{input}\n\n"
                "Instructions:\n"
                "- Use professional medical terminology\n"
                "- If applicable, structure the answer with headings or bullet points\n"
                "- Clearly mention any contraindications, precautions, or limitations if present\n"
                "- If the answer cannot be derived from the references, respond with: "
                "'The provided documents do not contain sufficient information to answer this question.'"
            )
        ])
                
        try: 
            vectorstore=get_vectorstore()
            if vectorstore is None:
                st.error("Failed to load the vector store")

            GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
            GROQ_MODEL_NAME = "llama-3.1-8b-instant"  # Change to any supported Groq model
            llm = ChatGroq(
                model=GROQ_MODEL_NAME,
                temperature=0.5,
                max_tokens=512,
                api_key=GROQ_API_KEY,
            )
            
            # retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")

            # Document combiner chain (stuff documents into prompt)
            combine_docs_chain = create_stuff_documents_chain(llm, CUSTOM_RAG_PROMPT)

            # Retrieval chain (retriever + doc combiner)
            rag_chain = create_retrieval_chain(vectorstore.as_retriever(search_kwargs={'k': 3}), combine_docs_chain)

            response=rag_chain.invoke({'input': prompt}) # input, question

            result=response["answer"]

            # st.write(rag_chain.input_schema.model_fields) # to confirm schema

            st.chat_message('assistant').markdown(result)
            st.session_state.messages.append({'role':'assistant', 'content': result})

        except Exception as e:
            st.error(f"Error: {str(e)}")

if __name__ == "__main__":
    main()