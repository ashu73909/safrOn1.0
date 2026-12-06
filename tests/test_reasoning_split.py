from app.inference.llama_runtime import split_reasoning


def test_no_think_tag_returns_text_unchanged():
    reasoning, response = split_reasoning("Paris is the capital of France.")
    assert reasoning is None
    assert response == "Paris is the capital of France."


def test_single_think_block_is_extracted():
    text = "<think>Let me consider this.\nOkay, the answer is clear.</think>Paris is the capital of France."
    reasoning, response = split_reasoning(text)
    assert reasoning == "Let me consider this.\nOkay, the answer is clear."
    assert response == "Paris is the capital of France."


def test_think_block_with_surrounding_whitespace_is_trimmed():
    text = "  <think>  reasoning here  </think>  \n\n  The answer.  "
    reasoning, response = split_reasoning(text)
    assert reasoning == "reasoning here"
    assert response == "The answer."


def test_multiple_think_blocks_are_joined():
    text = "<think>first thought</think>Some interim text<think>second thought</think>Final answer."
    reasoning, response = split_reasoning(text)
    assert reasoning == "first thought\n\nsecond thought"
    assert response == "Some interim textFinal answer."


def test_think_tag_is_case_insensitive():
    text = "<THINK>reasoning</THINK>The answer."
    reasoning, response = split_reasoning(text)
    assert reasoning == "reasoning"
    assert response == "The answer."


def test_empty_response_after_stripping_gets_a_clear_fallback_message():
    text = "<think>spent the whole budget thinking and never answered</think>"
    reasoning, response = split_reasoning(text)
    assert reasoning == "spent the whole budget thinking and never answered"
    assert "ran out of tokens" in response


def test_unclosed_think_tag_is_left_alone_not_silently_dropped():
    """
    A truncated <think> block (hit max_tokens mid-reasoning, no closing
    tag) should NOT be treated as reasoning — guessing at unterminated
    content risks silently discarding what might actually be an answer.
    """
    text = "<think>still reasoning and never finished because tokens ran out"
    reasoning, response = split_reasoning(text)
    assert reasoning is None
    assert response == text.strip()


def test_empty_think_block_is_treated_as_no_reasoning():
    text = "<think>   </think>The answer."
    reasoning, response = split_reasoning(text)
    assert reasoning is None
    assert response == "The answer."


def test_looks_like_leaked_reasoning_true_for_unclosed_tag():
    from app.inference.llama_runtime import looks_like_leaked_reasoning

    text = "<think>never finished thinking"
    assert looks_like_leaked_reasoning(text) is True


def test_looks_like_leaked_reasoning_false_for_clean_answer():
    from app.inference.llama_runtime import looks_like_leaked_reasoning

    assert looks_like_leaked_reasoning("Paris is the capital of France.") is False


def test_looks_like_leaked_reasoning_false_after_properly_closed_tag_is_stripped():
    """
    A properly closed <think>...</think> block is fully removed by
    split_reasoning before this check would ever see it — confirms the
    two functions compose correctly end-to-end.
    """
    from app.inference.llama_runtime import looks_like_leaked_reasoning

    _, response = split_reasoning("<think>reasoning</think>The answer.")
    assert looks_like_leaked_reasoning(response) is False
