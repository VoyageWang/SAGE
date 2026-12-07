---
name: math_reasoning
description: |
  Solve math problems, symbolic reasoning, and numerical computation tasks presented in images by extracting expressions and computing results with code.
version: 1.0.0
domain_tags: [math, calculate, compute, solve, equation, number, formula, symbolic, logic, arithmetic]
tools: [code_interpreter]
inputs:
  - image: "PIL.Image - image containing math problem, chart, or symbolic puzzle"
outputs:
  - answer: "str - computed answer (number, expression, or option text/letter if explicitly requested)"
triggers:
  - "calculate the value"
  - "what is the result"
  - "solve the equation"
  - "compute the answer"
  - "mathematical expression"
  - "what number"
  - "how many total"
  - "sum of"
  - "find the value"
---

# Math Reasoning (v1.0)

## When to Use
- **Task patterns**: Arithmetic from images, chart reading, symbolic puzzles, equation solving, counting with computation
- **Visual signals**: Numbers, equations, charts, tables, mathematical symbols in the image

## DECIDE FIRST: Do You Need Code?
- This task ALWAYS requires code for computation.
- Even if you can read the numbers, use code to compute and verify.

## REQUIRED WORKFLOW

### Step 1: Identify the Problem Type
Observe the image and determine:
- Is it a written equation/expression?
- Is it a chart/graph requiring data extraction?
- Is it a symbolic/logic puzzle with rules?
- Is it a geometric/spatial math problem?

### Step 2: Extract Visual Information
```python
from components.expression_extractor import extract_numbers_from_region

# Crop and enhance the relevant region
enhanced = extract_numbers_from_region(image, region=(x1, y1, x2, y2))
```
Observe the enhanced image to read numbers/symbols clearly.

### Step 3: Compute with Code
```python
# Example: direct computation
result = 3 * 7 + 12  # replace with actual extracted values

# Example: symbolic pattern
# If the puzzle has rules like "each symbol = a number", solve the system
from sympy import symbols, solve  # if available
# Or use basic Python logic
```

### Step 4: Verify
- Double-check the computation by re-reading the image.
- For multiple choice, verify your answer matches one of the options exactly.

## Stopping Conditions
- You have computed a definitive numerical answer.
- For multiple choice, your computed value matches one option.
- Maximum 3 code turns.

## Output Format
Use the global final-answer contract. Examples:
- Multiple choice mapping explicitly requested: `<answer>final: FOUND | answer: C | evidence: computed value matches option C</answer>`
- Numerical: `<answer>final: FOUND | answer: 42 | evidence: Python computation from the extracted expression gives 42</answer>`
- Expression: `<answer>final: FOUND | answer: 2x + 3 | evidence: simplified extracted expression equals 2x + 3</answer>`
- Do NOT include full computation steps in the answer field; keep the evidence concise.

## Tips
- Always use Python for arithmetic — don't do mental math.
- For chart reading: crop individual bars/segments and measure pixel heights to estimate values.
- For symbolic puzzles: set up equations and solve systematically.
- If the image has a table, use `grid_to_values()` to extract cell contents.
