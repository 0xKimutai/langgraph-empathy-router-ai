#  LangGraph empathy Router AI

An **adaptive, multi-agent chatbot** built with **LangGraph** and **LangChain**, capable of dynamically classifying user messages as either *emotional* or *logical* — and routing them to specialized AI agents for appropriate responses.

---

## Overview

This project demonstrates how to combine **LangGraph’s** state-based graph workflows with **LangChain’s** structured LLM outputs to create a truly intelligent chatbot that “thinks before replying.”

Depending on the tone and content of a user’s message, the system decides whether to:

-  **Send it to a Therapist Agent** → responds with empathy, care, and emotional understanding  
-  **Send it to a Logical Agent** → responds with facts, reasoning, and practical information  

The result is a conversation that *feels human* yet *thinks logically* when required.

---

##  Features

 **Dynamic Message Classification** — Detects if a message is emotional or logical  
 **Graph-Based Routing** — Uses LangGraph to direct messages to the correct agent  
 **Multi-Agent Architecture** — Two specialized LLM personas  
 **Structured Output Parsing** — Uses Pydantic for clean, validated model responses  
 **LLM-Powered Logic** — Built on `gpt-4o-mini` via LangChain  

---

##  Architecture

``
User → Classifier → Router ──► Therapist Agent ──► END
└────► Logical Agent ─────► END
``


Each node in the graph is a function that processes or routes the message:
- **Classifier:** Determines if message is emotional/logical  
- **Router:** Chooses next agent  
- **Therapist Agent:** Empathetic response generator  
- **Logical Agent:** Rational, fact-based response generator  

---

##  Installation

###  Clone the repo
```bash
git clone https://github.com/0xKimutai/langgraph-empathy-router-ai.git
cd langgraph-empathy-router-ai
```
## Install dependencies
```bash
uv add ipykernel langchain"[anthropic]" langgraph>=1.0.0 openai>=2.5.0 python-dotenv>=1.1.1
```
## Run the chatbot
```bash
uv run main.py
```