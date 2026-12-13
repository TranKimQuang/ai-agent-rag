from app.question_review import review_question


def test_missing_initial_character_gets_confirmable_suggestion() -> None:
    review = review_question("ì sao RAG cần retrieval?")

    assert review.needs_confirmation is True
    assert review.suggested_question == "Vì sao RAG cần retrieval?"


def test_dangling_question_requires_edit_without_guessing() -> None:
    review = review_question("RAG được xây dựng dựa trên")

    assert review.needs_confirmation is True
    assert review.suggested_question is None


def test_complete_question_passes_unchanged() -> None:
    review = review_question("Retrieval collapse là hiện tượng gì?")

    assert review.needs_confirmation is False


def test_missing_first_character_is_suggested_from_document_terms() -> None:
    review = review_question(
        "etrieval collapse là hiện tượng gì?",
        {"Retrieval", "collapse", "generation"},
    )

    assert review.needs_confirmation is True
    assert review.suggested_question == "Retrieval collapse là hiện tượng gì?"


def test_multiple_typos_are_normalized_across_the_whole_question() -> None:
    review = review_question(
        "etrieval cllapse là hiện tượng gì?",
        {"RETRIEVAL", "generation"},
    )

    assert review.needs_confirmation is True
    assert review.suggested_question == "Retrieval collapse là hiện tượng gì?"


def test_english_dictionary_works_without_document_vocabulary() -> None:
    review = review_question("What is cllapse?", set())

    assert review.suggested_question == "What is collapse?"


def test_vietnamese_words_are_not_changed_by_english_dictionary() -> None:
    review = review_question(
        "Retrieval collapse là hiện tượng gì?",
        {"Retrieval", "collapse", "tương"},
    )

    assert review.needs_confirmation is False


def test_transposed_characters_are_detected() -> None:
    review = review_question(
        "Retreival collapse là gì?",
        {"Retrieval", "collapse"},
    )

    assert review.suggested_question == "Retrieval collapse là gì?"


def test_ambiguous_document_term_is_not_silently_guessed() -> None:
    review = review_question("esting hoạt động thế nào?", {"Testing", "Resting"})

    assert review.needs_confirmation is False


def test_valid_common_word_is_not_changed_to_corpus_inflection() -> None:
    review = review_question(
        "RAG vượt BART bao nhiêu điểm BLEU trên Open MS-MARCO NLG?",
        {"Opens", "MARCO", "Sequence"},
    )

    assert review.needs_confirmation is False
