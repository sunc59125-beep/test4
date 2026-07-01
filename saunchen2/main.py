import json
import os
from dotenv import load_dotenv
from openai import OpenAI
from strategies import ReAct, PlanExecute, SelfConsistency, TreeOfThought
from eval_utils import match_answer, get_95_ci

load_dotenv()

class SimpleLLM:
    def __init__(self):
        self.client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL")
        )
        self.model = os.getenv("MODEL")
        self.last_prompt = 0
        self.last_comp = 0

    def chat(self, prompt):
        res = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role":"user","content":prompt}]
        )
        self.last_prompt = res.usage.prompt_tokens
        self.last_comp = res.usage.completion_tokens
        return type("RespObj",(),{
            "content":res.choices[0].message.content,
            "prompt_tokens":self.last_prompt,
            "completion_tokens":self.last_comp
        })

def main():
    llm = SimpleLLM()
    strategies = [ReAct(), PlanExecute(), SelfConsistency(), TreeOfThought()]

    with open("eval_data.json","r",encoding="utf-8") as f:
        dataset = json.load(f)

    print("===== Start Full Evaluation =====")
    correct_count = {s.name:0 for s in strategies}
    total_ques = len(dataset)

    for item in dataset:
        question = item["q"]
        ground_truth = item["a"]
        for strat in strategies:
            result = strat.run(question, llm)
            if match_answer(result["answer"], ground_truth):
                correct_count[strat.name] += 1

    print("\n===== Evaluation Result (Accuracy + 95% CI) =====")
    for name, corr in correct_count.items():
        acc = corr / total_ques
        low, high = get_95_ci(corr, total_ques)
        print(f"{name}: Correct {corr}/{total_ques} | Acc: {acc:.2f} | 95%CI: [{low}, {high}]")

    print("\n===== Single Case Demo =====")
    demo_question = "A farmer has 12 cows, buys 8 more cows and sells 5 cows. How many cows are left?"
    for s in strategies:
        out = s.run(demo_question, llm)
        print(f"\n[{out['name']}]\nAnswer: {out['answer'][:100]}...")

if __name__ == "__main__":
    main()