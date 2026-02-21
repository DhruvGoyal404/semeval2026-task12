import json
import re
from tqdm import tqdm
import torch

# ============ LOAD DATA DIRECTORY ============
with open("/smtg/data_dir.txt", "r") as f:
    DATA_DIR = f.read().strip()

# ============ LOAD DATA ============
def load_questions(filepath):
    questions = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                questions.append(json.loads(line))
    return questions

def load_docs(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)

train_questions = load_questions(f"{DATA_DIR}/train_data/questions.jsonl")
train_docs = load_docs(f"{DATA_DIR}/train_data/docs.json")
dev_questions = load_questions(f"{DATA_DIR}/dev_data/questions.jsonl")
dev_docs = load_docs(f"{DATA_DIR}/dev_data/docs.json")
test_questions = load_questions(f"{DATA_DIR}/test_data/questions.jsonl")
test_docs = load_docs(f"{DATA_DIR}/test_data/docs.json")

train_topic_docs = {item["topic_id"]: item for item in train_docs}
dev_topic_docs = {item["topic_id"]: item for item in dev_docs}
test_topic_docs = {item["topic_id"]: item for item in test_docs}

# ============ PROMPT TEMPLATE ============
def create_prompt(question, docs_for_topic, max_doc_chars=4000):
    context_parts = []
    total_chars = 0
    if docs_for_topic and "docs" in docs_for_topic:
        for doc in docs_for_topic["docs"]:
            content = doc.get("content", doc.get("snippet", ""))
            title = doc.get("title", "")
            doc_text = f"[{title}]: {content}"
            if total_chars + len(doc_text) < max_doc_chars:
                context_parts.append(doc_text)
                total_chars += len(doc_text)
            else:
                remaining = max_doc_chars - total_chars
                if remaining > 100:
                    context_parts.append(doc_text[:remaining] + "...")
                break
    context = "\n\n".join(context_parts) if context_parts else "No additional context available."
    prompt = f"""You are an expert at abductive reasoning — identifying the most plausible CAUSE of an event.

## Task
Given an EVENT, analyze the OPTIONS and determine which option(s) represent the most plausible direct CAUSE of the event.
Use the CONTEXT documents to support your reasoning.

## Rules
1. A correct option must describe an event that DIRECTLY CAUSED the target event
2. Multiple options may be correct
3. Option D ("None of the above") is correct ONLY if A, B, and C are all incorrect
4. Causes must occur BEFORE the effect

## Context Documents
{context}

## Event (Effect)
{question['target_event']}

## Options
A: {question['option_A']}
B: {question['option_B']}
C: {question['option_C']}
D: {question['option_D']}

## Reasoning
Think step by step, then give your final answer.

Return your answer in EXACTLY this format:
ANSWER: A
or
ANSWER: A,C
or
ANSWER: D
"""
    return prompt

# ============ INFERENCE FUNCTION ============
def predict_answer(question, topic_docs, tokenizer, model, max_new_tokens=512):
    prompt = create_prompt(question, topic_docs)
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=4096
    ).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )
    return response

def extract_answer(response):
    patterns = [
        r"ANSWER:\s*([A-D](?:,[A-D])*)",
        r"Final [Aa]nswer:\s*([A-D](?:,[A-D])*)",
        r"\b([A-D](?:,[A-D])*)\b\s*$"
    ]
    for pattern in patterns:
        match = re.search(pattern, response)
        if match:
            opts = sorted(set(match.group(1).replace(" ", "").split(",")))
            return ",".join(opts)
    tail = response[-200:]
    found = re.findall(r"\b([A-D])\b", tail)
    if found:
        return ",".join(sorted(set(found)))
    return "D"
