import os
import requests
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="Resume RAG Chatbot", page_icon="🤖", layout="wide")
st.title("🤖 Resume-Based AI Interview Chatbot")
st.write("Upload resume PDF, ask questions, generate interview questions, and improve resume.")


def extract_text_from_pdf(pdf_file):
    text = ""
    reader = PdfReader(pdf_file)
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text


def split_text(text, chunk_size=800):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i + chunk_size]))
    return chunks


def retrieve_relevant_chunks(question, chunks, top_k=3):
    question_words = set(question.lower().split())
    scored_chunks = []

    for chunk in chunks:
        chunk_words = set(chunk.lower().split())
        score = len(question_words.intersection(chunk_words))
        scored_chunks.append((score, chunk))

    scored_chunks.sort(reverse=True, key=lambda x: x[0])
    return [chunk for score, chunk in scored_chunks[:top_k]]


def ask_groq(prompt):
    if not GROQ_API_KEY:
        return "GROQ_API_KEY missing ! please add env "

    url = "https://api.groq.com/openai/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    data = {
        "model": "llama-3.3-70b-versatile",
        "messages": [
            {"role": "system", "content": "You are a helpful AI resume assistant."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.3
    }

    response = requests.post(url, headers=headers, json=data)

    if response.status_code != 200:
        return f"Error: {response.text}"

    return response.json()["choices"][0]["message"]["content"]


uploaded_file = st.file_uploader("Upload Resume PDF", type=["pdf"])

if uploaded_file:
    resume_text = extract_text_from_pdf(uploaded_file)

    if resume_text.strip() == "":
        st.error("PDF se text extract nahi ho pa raha.")
    else:
        st.success("Resume uploaded successfully!")

        chunks = split_text(resume_text)

        tab1, tab2, tab3 = st.tabs([
            "Resume Q&A",
            "Interview Questions",
            "Resume Improvement"
        ])

        with tab1:
            st.header("📄 Ask Questions from Resume")

            question = st.text_input("Ask your question:")

            if st.button("Get Answer"):
                relevant_chunks = retrieve_relevant_chunks(question, chunks)

                context = "\n\n".join(relevant_chunks)

                prompt = f"""
Answer only using the resume context below.
If answer is not available, say: This information is not mentioned in the resume.

Resume Context:
{context}

Question:
{question}
"""

                answer = ask_groq(prompt)
                st.write(answer)

        with tab2:
            st.header("🎯 Generate Interview Questions")

            q_type = st.selectbox(
                "Question Type",
                [
                    "Technical Questions",
                    "HR Questions",
                    "Project-Based Questions",
                    "Skill-Based Questions",
                    "Mixed Questions"
                ]
            )

            num = st.slider("Number of Questions", 5, 20, 10)

            if st.button("Generate Questions"):
                prompt = f"""
Based on this resume, generate {num} {q_type}.
Make questions personalized.

Resume:
{resume_text}
"""
                result = ask_groq(prompt)
                st.write(result)

        with tab3:
            st.header("🚀 Resume Improvement Suggestions")

            if st.button("Analyze Resume"):
                prompt = f"""
Analyze this resume and suggest improvements.

Focus on:
1. Projects
2. Skills
3. ATS keywords
4. Resume bullet points
5. Placement readiness

Resume:
{resume_text}
"""
                result = ask_groq(prompt)
                st.write(result)

else:
    st.info("Please upload your resume PDF.")