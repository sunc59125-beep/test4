class Calculator:
    def calculate(self, expr):
        try:
            return str(eval(expr))
        except:
            return "Calculation Error"