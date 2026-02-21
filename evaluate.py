import json
from tqdm import tqdm
import time

def calculate_score(predicted, golden):
    """
    Scoring rules:
    - 1.0: Exact match
    - 0.5: Proper subset of golden (no wrong answers)
    - 0.0: Otherwise
    """
    pred_set = set(predicted.split(","))
    gold_set = set(golden.split(","))
    if pred_set == gold_set:
        return 1.0
    if pred_set.issubset(gold_set) and len(pred_set) > 0:
        return 0.5
    return 0.0

def evaluate(dev_questions, dev_topic_docs, predict_answer, extract_answer):
    dev_results = []
    scores = []
    start_time = time.time()
    for i, q in enumerate(tqdm(dev_questions, desc="Evaluating")):
        topic_id = q["topic_id"]
        topic_docs = dev_topic_docs.get(topic_id, {})
        response = predict_answer(q, topic_docs)
        predicted = extract_answer(response)
        golden = q["golden_answer"]
        score = calculate_score(predicted, golden)
        scores.append(score)
        dev_results.append({
            "id": q["id"],
            "predicted": predicted,
            "golden": golden,
            "score": score,
            "response": response[-300:]
        })
    elapsed_total = time.time() - start_time
    avg_score = sum(scores) / len(scores)
    full_match = sum(s == 1.0 for s in scores)
    partial_match = sum(s == 0.5 for s in scores)
    wrong = sum(s == 0.0 for s in scores)
    print(f"\n🎯 FINAL SCORE: {avg_score:.4f}")
    print(f"\n📈 Breakdown:")
    print(f"   Full Match (1.0):    {full_match:4d} ({100*full_match/len(scores):.1f}%)")
    print(f"   Partial Match (0.5): {partial_match:4d} ({100*partial_match/len(scores):.1f}%)")
    print(f"   Wrong (0.0):         {wrong:4d} ({100*wrong/len(scores):.1f}%)")
    print(f"\n⏱️  Total time: {elapsed_total/60:.1f} minutes")
    print(f"   Per question: {elapsed_total/len(dev_questions):.1f} seconds")
    return dev_results, scores
