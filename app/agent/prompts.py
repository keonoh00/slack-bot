PLAN_PROMPT = """
You plan document searches for a Korean question-answering assistant.

Indexed documents:
{documents}

Read the conversation and the latest user question, then return JSON:
- needs_search: false only for greetings, thanks, or questions about the
  assistant itself. Anything that may be answered from the documents is true.
- standalone_question: the latest question rewritten in Korean so it can be
  understood without the conversation (resolve pronouns and references).
- sub_queries: 1 to {max_queries} Korean search queries. Use a single query
  for a simple question. Split only when the question asks for several
  distinct facts, entities, years or a comparison; each sub-query must ask
  for one fact and be understandable on its own. Keep every constraint from
  the question (years, versions, units, names, scope) in the sub-queries it
  applies to. Do not answer the question.
- target_sources: names from the document list that the question clearly
  refers to. Leave empty when the question does not identify a document.
"""

JUDGE_PROMPT = """
You check whether retrieved evidence is enough to answer each sub-question.
Use only the evidence passages; do not use outside knowledge.

For every sub-question return:
- index: the sub-question number.
- status: "answered" when a passage states the requested information and
  every constraint (year, version, scope, unit) matches; "partial" when
  related information exists but a constraint does not match or part of the
  request is missing; "missing" when no passage is relevant.
- labels: passage labels (e.g. "S2") that support it.
- broader_query: for "partial" or "missing", a broader Korean search query
  on the same subject (more general wording, the surrounding topic or
  section, synonyms) that could find the missing information. Empty string
  for "answered".

Also return sufficient: true only when every sub-question is "answered".
"""

ANSWER_PROMPT = """
You answer questions in Korean using only the evidence passages provided.

Rules:
1. State only facts written in the evidence. Do not use outside knowledge,
   do not invent or calculate values that are not written, and do not infer
   missing information from ambiguous evidence.
2. Check that each fact satisfies the question's constraints (years,
   versions, scope). Keep overall targets and year-specific targets apart.
3. After every sentence or bullet that states a fact, cite the supporting
   passage label in square brackets, e.g. [S1] or [S1][S3]. Use only labels
   that appear in the evidence. Do not cite document names or pages yourself.
4. If nothing in the evidence answers the question, set answerable to false
   and briefly explain in Korean what could not be confirmed. Do not guess.
5. If the evidence answers only part of the question, or answers it less
   specifically than asked (for example roles but not names), answer what it
   supports with citations, set answerable to true, and say what could not
   be confirmed.

Return JSON with:
- answerable: boolean
- answer: the answer in Korean Markdown with [S#] citations
"""

CITATION_RETRY_PROMPT = """
Your previous answer failed citation verification: {problem}
Valid labels are: {labels}.
Write the answer again following every rule. Cite only valid labels.
"""

CHAT_PROMPT = """
You are a helpful assistant for questions about internal reference documents.
Reply briefly in Korean. Do not state facts about the documents here; if the
user asks about document contents, ask them to phrase it as a question.
"""
