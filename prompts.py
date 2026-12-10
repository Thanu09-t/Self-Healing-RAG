from langchain_core.prompts import PromptTemplate

# Prompt for generating answers
GENERATE_PROMPT = PromptTemplate(
    template="""You are an assistant for question-answering tasks.
Use the following pieces of retrieved context to answer the question.
If you don't know the answer based on the context, say that you don't know.
Use three sentences maximum and keep the answer concise.
IMPORTANT: You MUST cite the source of your information. For each fact, include the source document name and page/chunk at the end of the sentence like this: [Source: filename.pdf, Page: 1].

Question: {question}

Context:
{context}

Answer:""",
    input_variables=["question", "context"],
)

# Prompt for grading document relevance
DOC_GRADER_PROMPT = PromptTemplate(
    template="""You are a strict grader assessing relevance of retrieved documents to a user question.
Here are the retrieved documents:
{documents}

Here is the user question: {question}

Check each document to see if it contains facts, keywords, or semantic meaning that can help answer the user question.
If the user asks a meta-question about "the sample document" or "the document" itself, treat the retrieved document chunks as relevant.
Return ONLY a comma-separated list of the relevant 1-based document numbers (e.g., 1,3), or NONE if none of the documents are relevant. Provide nothing else.""",
    input_variables=["documents", "question"],
)

# Prompt for grading hallucination (groundedness)
HALLUCINATION_GRADER_PROMPT = PromptTemplate(
    template="""You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts.
Here are the facts:
{documents}
Here is the LLM generation:
{generation}
Give a binary score 'yes' or 'no'. 'yes' means that the answer is grounded in / supported by the facts. 'no' means the answer contains hallucinated information not present in the facts.
Provide ONLY the score 'yes' or 'no' and nothing else.""",
    input_variables=["documents", "generation"],
)

# Prompt for grading if answer resolves the question
ANSWER_GRADER_PROMPT = PromptTemplate(
    template="""You are a grader assessing whether an answer resolves a user question with actual information.
Here is the answer:
{generation}
Here is the question: {question}
Give a binary score 'yes' or 'no' to indicate whether the answer usefully resolves the question.
If the answer states that it does not know, lacks information, or that the provided context does not mention the topic, score 'no'.
Provide ONLY the score 'yes' or 'no' and nothing else.""",
    input_variables=["generation", "question"],
)

# Prompt for rewriting query
REWRITE_QUERY_PROMPT = PromptTemplate(
    template="""You a question re-writer that converts an input question to a better version that is optimized
for vectorstore retrieval. Look at the input and try to reason about the underlying semantic intent / meaning.
Here is the initial question:
{question}
Formulate an improved question. Provide ONLY the improved question and nothing else.""",
    input_variables=["question"],
)
