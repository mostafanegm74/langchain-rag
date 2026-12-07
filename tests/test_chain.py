from langchain_core.language_models.fake_chat_models import FakeListChatModel

from lcrag.chain import NOT_FOUND, RagChain, is_arabic


def test_abstains_on_out_of_scope_questions_in_the_right_language(store):
    chain = RagChain(store, min_score=0.25)
    a = chain.ask("What is the capital of France?")
    assert not a.answered and a.mode == "abstained" and a.answer == NOT_FOUND["en"]
    a = chain.ask("ما هي عاصمة فرنسا؟")
    assert a.answer == NOT_FOUND["ar"]
    assert a.sources  # sources are still returned for inspection


def test_extractive_answer_without_llm(store):
    a = RagChain(store).ask("How many days of annual leave do employees get?")
    assert a.answered and a.mode == "extractive"
    assert "21 working days" in a.answer
    assert a.sources[0]["source"] == "annual_leave.en"


def test_llm_mode_uses_the_chain(store):
    llm = FakeListChatModel(responses=["Employees get 21 working days [1]."])
    a = RagChain(store, llm=llm).ask("How many days of annual leave do employees get?")
    assert a.mode == "llm" and a.answer.endswith("[1].")


def test_is_arabic():
    assert is_arabic("كم يوم؟") and not is_arabic("how many days?")
