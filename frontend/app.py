import streamlit as st
import requests

st.set_page_config(page_title="RAG PDF Assistant")
st.title("📄 RAG PDF Question Answering")

question = st.text_input("Ask a question based on the PDF:")

if st.button("Ask"):
    if not question.strip():
        st.warning("Please enter a question")
    else:
        with st.spinner("Thinking..."):
            response = requests.post(
                "http://127.0.0.1:8001/ask",
                json={"question": question}
            )

            if response.status_code == 200:
                st.success(response.json()["answer"])
            else:
                st.error("Backend error")


