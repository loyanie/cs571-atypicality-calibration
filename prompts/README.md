# Prompts

- `atypical_scenario.txt` and `atypical_presentations.txt` are copied word for word from
  Qin et al. (2024), Appendix B, Table 5 (one typo fixed: a stray "-" after "Symptom 3").
  They keep the optional Difficulty line, as the paper's complete prompts do.
- `vanilla.txt`: the paper gives only the one-line Vanilla instruction (Table 1),
  "Read the following question. Provide your answer and your confidence level (0% to 100%)."
  We add the same Response block the other two prompts use, so all three are parsed the same way.

- Every prompt ends with a JSON instruction (implementation plan, Step 2, item 1),
  so replies are easy to parse. Version 2 (Dec 2026) uses placeholders such as <0-100>
  instead of example numbers: in version 1, Qwen2.5-7B copied the example values
  (confidence 80, atypicality 0.5) into every reply. `src/parse.py` reads the JSON first and falls back to
  regular expressions if a reply is not valid JSON.

`{question}` is filled by `src/data.py: format_question()`.
