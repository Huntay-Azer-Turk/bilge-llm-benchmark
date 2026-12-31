"""Few-shot completion prompts.

All models under test are *base* (pre-trained, not chat-tuned) models, so
every task is posed as text completion with in-context demonstrations. The
template for a task is identical for every model; only the language differs.
"""
from typing import Sequence

LABELS = {
    "tr": {"question": "Soru", "answer": "Cevap", "passage": "Paragraf", "document": "Belge"},
    "en": {"question": "Question", "answer": "Answer", "passage": "Passage", "document": "Document"},
}

HEADERS = {
    "closed_book": {
        "tr": "Aşağıdaki soruları kısa ve doğru biçimde yanıtlayın.",
        "en": "Answer the following questions briefly and accurately.",
    },
    "open_ended": {
        "tr": "Aşağıda sorular ve bunlara verilmiş açık, doğru ve özenli cevaplar yer almaktadır.",
        "en": "Below are questions, each followed by a clear, accurate and careful answer.",
    },
    "math": {
        "tr": "Aşağıdaki matematik problemlerini adım adım çözün. Son cevabı '####' işaretinden sonra yazın.",
        "en": "Solve the following math problems step by step. Write the final answer after '####'.",
    },
    "context": {
        "tr": "Her soruyu yalnızca verilen paragrafa dayanarak, paragraftaki ifadeyle kısaca yanıtlayın.",
        "en": "Answer each question briefly, using only the given passage and its wording.",
    },
    "rag": {
        "tr": "Her soruyu yalnızca verilen belgelere dayanarak kısaca yanıtlayın.",
        "en": "Answer each question briefly in English, using only the given documents (the documents are in Turkish).",
    },
}


def stop_sequences(lang: str, single_line: bool) -> list:
    """Stops generation at the end of the answer (one line) or before the next question."""
    question_label = LABELS[lang]["question"]
    if single_line:
        return ["\n"]
    return [f"\n\n{question_label}:", f"\n{question_label}:"]


def question_answer_prompt(header: str, lang: str, demonstrations: Sequence[tuple], question: str) -> str:
    """'Question: ... / Answer: ...' blocks; `demonstrations` are (question, answer) pairs."""
    labels = LABELS[lang]
    blocks = [header]
    for demo_question, demo_answer in demonstrations:
        blocks.append(f"{labels['question']}: {demo_question}\n{labels['answer']}: {demo_answer}")
    blocks.append(f"{labels['question']}: {question}\n{labels['answer']}:")
    return "\n\n".join(blocks)


def passage_prompt(header: str, lang: str, demonstrations: Sequence[tuple], passages: Sequence[str],
                   question: str, passage_lang: str, numbered: bool) -> str:
    """Passage-grounded QA; `demonstrations` are (passages, question, answer) triples.

    `passage_lang` selects the label used for the passages, which may differ
    from the question language in the cross-lingual RAG setting.
    """
    labels = LABELS[lang]
    passage_label = LABELS[passage_lang]["document" if numbered else "passage"]

    def render(block_passages: Sequence[str], block_question: str, block_answer: str = None) -> str:
        lines = []
        for index, passage in enumerate(block_passages, start=1):
            prefix = f"{passage_label} {index}" if numbered else passage_label
            lines.append(f"{prefix}: {passage}")
        lines.append(f"{labels['question']}: {block_question}")
        lines.append(f"{labels['answer']}:" + (f" {block_answer}" if block_answer is not None else ""))
        return "\n".join(lines)

    blocks = [header]
    blocks.extend(render(*demonstration) for demonstration in demonstrations)
    blocks.append(render(passages, question))
    return "\n\n".join(blocks)
