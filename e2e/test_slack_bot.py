"""Questions asked by mentioning the bot, answered from the e2e/corpus documents.

The answers are written by the LLM, so the checks look for the facts and
sources an answer must contain rather than for exact wording. Each fact is
chosen so that it only appears in one document, next to a similar but wrong
value (VPN password 75 days vs. system password 90 days, application deadline
16:00 vs. core time until 15:00).
"""

import re

import pytest

LEAVE = "휴가_규정.md"
REMOTE_WORK = "재택근무_지침.txt"
SECURITY = "정보보안_규정.pdf"


def states(text: str, pattern: str) -> bool:
    # A number not glued to other digits: "8일" must not match "18일".
    return re.search(rf"(?<!\d){pattern}", text) is not None


def sources(reply: str) -> str:
    """The sources list the bot appends to an answer."""
    _, _, listed = reply.partition("*출처*")
    return listed


@pytest.fixture(scope="module")
def carryOver(bot):
    # Delivered twice, as Slack retries an event it thinks went unanswered.
    return bot.mention("연차 휴가는 다음 해로 며칠까지 이월할 수 있어?", redeliver=True)


def test_answer_gives_the_documented_limit(carryOver):
    assert carryOver.result.status == "answered"
    assert carryOver.result.verification.ok
    assert states(carryOver.reply, r"8\s*일"), carryOver.reply


def test_answer_lists_the_document_it_came_from(carryOver):
    assert LEAVE in sources(carryOver.reply), carryOver.reply


def test_redelivered_event_is_answered_once(carryOver):
    assert carryOver.published == 1
    assert len(carryOver.replies) == 1


def test_status_is_shown_while_answering_and_cleared_after(carryOver):
    assert carryOver.statuses[0] == "답변 작성 중..."
    assert carryOver.statuses[-1] == ""


def test_question_spanning_two_documents_is_answered_from_both(bot):
    exchange = bot.mention(
        "연차는 다음 해로 며칠까지 이월되고, VPN 비밀번호는 며칠마다 바꿔야 해?"
    )

    assert exchange.result.status == "answered"
    assert states(exchange.reply, r"8\s*일"), exchange.reply
    assert states(exchange.reply, r"75\s*일"), exchange.reply
    assert LEAVE in sources(exchange.reply), exchange.reply
    assert SECURITY in sources(exchange.reply), exchange.reply


def test_follow_up_in_a_thread_is_read_with_the_earlier_messages(bot):
    exchange = bot.mention(
        "그럼 신청은 언제까지 해야 해?",
        history=[
            ("user", "<@U0E2EBOT> 재택근무는 일주일에 몇 번까지 할 수 있어?"),
            ("bot", "재택근무는 주 3회까지 할 수 있습니다."),
        ],
    )

    assert len(exchange.history) == 2
    assert exchange.result.status == "answered"
    assert "목요일" in exchange.reply, exchange.reply
    assert re.search(r"16\s*시|16:00|오후\s*4\s*시", exchange.reply), exchange.reply
    assert REMOTE_WORK in sources(exchange.reply), exchange.reply


def test_question_the_documents_do_not_cover_is_not_answered(bot):
    exchange = bot.mention("사내 피트니스센터는 몇 시까지 운영해?")

    assert exchange.result.status == "unanswerable", exchange.reply
    assert not exchange.result.answerable
