from tools import Calculator
import time

class BaseStrategy:
    def __init__(self):
        self.calc = Calculator()
        self.name = ""

    def run(self, question, llm):
        raise NotImplementedError

class ReAct(BaseStrategy):
    def __init__(self):
        super().__init__()
        self.name = "ReAct"

    def run(self, question, llm):
        st = time.time()
        prompt = f"Question: {question}\nIf you need to calculate, write【CALC:expression】, then give final answer directly."
        res = llm.chat(prompt)
        content = res.content
        if "CALC:" in content:
            exp = content.split("CALC:")[-1].strip()
            ans = self.calc.calculate(exp)
            final = f"{content}\nResult: {ans}"
        else:
            final = content
        return {
            "name":self.name,
            "answer":final,
            "time":round(time.time()-st,2),
            "tokens":res.prompt_tokens+res.completion_tokens
        }

class PlanExecute(BaseStrategy):
    def __init__(self):
        super().__init__()
        self.name = "Plan-Execute"

    def run(self, question, llm):
        st = time.time()
        plan = llm.chat(f"Write step-by-step solution plan: {question}").content
        final_ans = llm.chat(f"Solve strictly follow this plan:\n{plan}\nOriginal question: {question}").content
        total_tok = llm.last_prompt + llm.last_comp
        return {
            "name":self.name,
            "answer":final_ans,
            "time":round(time.time()-st,2),
            "tokens":total_tok
        }

class SelfConsistency(BaseStrategy):
    def __init__(self):
        super().__init__()
        self.name = "Self-Consistency"
        self.sample = 3

    def run(self, question, llm):
        st = time.time()
        answers = []
        total_tok = 0
        for _ in range(self.sample):
            r = llm.chat(f"Solve this math problem step by step: {question}")
            answers.append(r.content)
            total_tok += r.prompt_tokens + r.completion_tokens
        final = answers[0]
        return {
            "name":self.name,
            "answer":final,
            "time":round(time.time()-st,2),
            "tokens":total_tok
        }

class TreeOfThought(BaseStrategy):
    def __init__(self):
        super().__init__()
        self.name = "Tree-of-Thought"

    def run(self, question, llm):
        st = time.time()
        ideas = llm.chat(f"Provide 2 different solving approaches: {question}").content
        final = llm.chat(f"Choose the best approach above and get final answer:\n{ideas}").content
        total_tok = llm.last_prompt + llm.last_comp
        return {
            "name":self.name,
            "answer":final,
            "time":round(time.time()-st,2),
            "tokens":total_tok
        }