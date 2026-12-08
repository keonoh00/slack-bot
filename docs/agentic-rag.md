# 에이전트 기반 RAG 파이프라인

Slack 질문에 사내 문서로 답하는 파이프라인을 LangGraph 기반 에이전트 구조로
바꾼 내용을 정리한다. 기존 구현은 커밋 `b97dc46`이고, 개선 구현은 이 문서와
같은 커밋에 들어 있다. 평가 결과는 [evaluation.md](evaluation.md)에 있다.

설계 원칙

- LLM은 모델 판단이 꼭 필요한 곳에만 쓴다: 질문 분석과 분해, 검색 결과
  판단과 다음 검색 결정, 답변 작성. 범위 조정 규칙, 중복 제거, 근거 충족
  판정, 재실행 대상 선택, 출처 ID 검증, 실행 한도 관리는 코드로 처리한다.
- 기존 검색 도구(Qdrant 하이브리드 검색과 크로스 인코더 재순위화, MCP
  `search_documents`)와 모델 서빙(vLLM)을 그대로 쓴다.
- 기존 API(`answerQuestion`), Celery 작업, Slack 응답 형식은 그대로다. 응답
  JSON에는 필드만 추가했다.

## 1. 기존 기능과 추가 기능 비교

| 항목 | 기존 (`b97dc46`) | 개선 | 코드 |
| --- | --- | --- | --- |
| 질문 분석 | 독립 질문으로 재작성하고 하위 질의 문자열 목록과 대상 문서 목록을 반환 | 질문 의도를 추가하고, 작업마다 검색 질의, 검색 목적, 필요한 근거, 대상 문서를 구조화해 반환 | `app/agent/planning.py` |
| 검색 실행 | `retrieve` 노드 하나가 모든 하위 질의를 한꺼번에 검색 | 작업마다 독립된 Retrieval Agent(서브그래프)를 LangGraph `Send`로 병렬 실행 | `app/agent/retrieval.py`, `app/agent/graph.py` |
| 관련성·충분성 판단 | `judge` 노드가 LLM 호출 한 번으로 모든 하위 질의를 판정 | 각 에이전트가 자기 작업의 근거만 판단. 기준 점수를 넘는 구절이 없으면 LLM을 부르지 않고 코드가 판정 | `app/agent/retrieval.py` |
| 검색 질의 재작성 | judge가 제안한 `broader_query`를 레벨 1에서 추가 검색 | 에이전트가 `rewrite`를 결정(다른 표현, 문서에 쓰인 용어, 상위 주제). 작업당 1회이고, 이미 검색한 질의이거나 어순만 바꾼 질의(글자 바이그램 유사도 0.8 이상)면 코드가 범위 확장으로 바꾼다 | `app/agent/retrieval.py` |
| 검색 범위·조건 조정 | 레벨 0→1→2 고정 확장 | 에이전트가 `widen`(전체 문서, 후보 확대, 주변 청크), `narrow`(특정 문서로 한정), `stop`을 선택하고 코드가 검증 | `app/agent/retrieval.py` |
| 추가 검색 여부 | 판정이 부족이면 무조건 다음 레벨 | 에이전트가 결정하고, 코드가 한도, 중복 검색, 너무 이른 포기를 검사 | `app/agent/retrieval.py` |
| 선택적 재실행 | 부족한 하위 질의 전부를 다음 레벨로 | 근거가 부족하고 더 시도할 것이 남은 작업만 재실행. 다른 작업이 근거를 찾은 문서를 힌트로 전달 | `app/agent/assessment.py` |
| 작업 상태 관리 | 하위 질의별 상태와 확장 횟수 | 작업별 `TaskRecord`: 검색 이력(호출마다 질의, 범위, 결과 수, 새 결과 수, 오류), 판단 이력, 근거 청크, 판단 모델에게 보여 준 청크, 상태(`answered`/`partial`/`missing`/`failed`), 종료 사유, 다음 검색 | `app/agent/state.py` |
| 중복 제거·출처 통합 | 청크 ID 기준으로 병합 | 같은 방식으로 병합하고, 에이전트끼리 같은 검색은 한 번만 호출해 결과를 공유하며, 작업이 이미 실행한 검색은 반복하지 않는다 | `app/agent/state.py`, `app/agent/evidence.py` |
| 실행 한도 | 확장 레벨 수(`RAG_MAX_EXPANSIONS`)만 | 라운드 수, 에이전트별 라운드당 검색 단계, 질문당 검색 도구 호출 수, 실행 시간 | `app/config/env.py` |
| 검색 실패 | 예외가 그대로 올라가 Slack에 오류 메시지 | 실패를 기록하고 1회 재시도, 다음 라운드에 1회 더. 그래도 실패하면 "검색 실패" 응답(다른 작업의 근거로 부분 답변은 가능) | `app/agent/retrieval.py`, `app/agent/assessment.py` |
| 전체 근거 판정 | judge의 `sufficient` 값 | 코드 판정: 모든 작업이 `answered`면 완전, 일부면 부분 답변(누락 요구사항 명시). 에이전트가 근거를 하나도 찾지 못했어도 기준 점수를 넘는 구절이 있으면 답변 모델이 판단하고, 그런 구절도 없을 때만 답변 모델 호출 없이 근거 없음 응답 | `app/agent/assessment.py` |
| 답변 생성 | 기존 답변 프롬프트 | 같은 프롬프트에 요구사항별 근거 상태 목록을 추가하고, 에이전트가 찾은 근거를 먼저 배치 | `app/agent/answering.py` |
| 출처 ID 검증 | 코드 검증, 1회 재생성, 실패 시 답변 전체 보류 | 그대로(변경 없음) | `app/agent/citations.py` |
| 근거로 답하지 못할 때 | 모든 하위 질의의 범위를 넓혀 재시도 | 해당 작업만 답변 단계의 피드백과 함께 재실행 | `app/agent/answering.py` |
| 관측성 | 단계별 소요 시간 | 단계별 LLM 호출 수, 검색 호출 수, 검색 실패 수, 라운드 수, 작업별 검색·판단 이력 | `app/agent/result.py` |

## 2. LangGraph 실행 구조

아래 그림은 `buildPipeline().get_graph(xray=1)`로 실제 그래프에서 뽑은 구조를
옮긴 것이다.

```mermaid
graph TD
    START([START]) --> plan
    plan -.->|"Send × 작업 수"| RA
    plan -.->|검색 불필요| chat
    RA --> assess
    assess -.->|"근거 부족 작업만 Send"| RA
    assess -.->|근거 있음| answer
    assess -.->|"근거 없음 / 검색 실패"| END([END])
    answer -.->|"근거로 답하지 못함: 해당 작업 Send"| RA
    answer -.-> END
    chat --> END

    subgraph RA["retrieval_agent (작업마다 1개, 병렬)"]
        s0([start]) --> search
        search -.-> review
        search -.->|"한도 / 더 검색할 것 없음"| report
        review -.->|"rewrite / widen / narrow / retry"| search
        review -.->|"answered / stop / 한도"| report
    end
```

| 노드 | 종류 | LLM 호출 | 하는 일 |
| --- | --- | --- | --- |
| `plan` | 에이전트 | 1회 | 질문 분석과 작업 분해. 결과 정리(중복 질의 제거, 문서 이름 검증, 실패 시 원문 질문 1개 작업)는 코드 |
| `retrieval_agent:search` | 코드 | 0 | 다음 검색을 계산하고 검색 도구 호출(병렬), 결과 병합, 이력 기록 |
| `retrieval_agent:review` | 에이전트 | 0~1회 | 기준 점수(`RAG_MIN_RERANK_SCORE`)를 넘는 구절이 없거나 검색이 실패하면 코드가 결정. 구절이 있으면 모델이 판단하고 코드가 검증 |
| `retrieval_agent:report` | 코드 | 0 | 작업 기록을 부모 그래프에 반환(`tasks` 리듀서로 병합) |
| `assess` | 코드 | 0 | 전체 근거 판정, 재실행 대상 선택, 근거 없음/검색 실패 응답 |
| `answer` | 에이전트 | 1회(+재생성 1회) | 답변 작성, 출처 ID 검증(코드), 거절 시 재실행 판단(코드) |
| `chat` | 에이전트 | 1회 | 인사 등 검색이 필요 없는 대화 |

### 상태

부모 그래프 상태(`PipelineState`, `app/agent/graph.py`)

| 키 | 내용 |
| --- | --- |
| `question`, `history` | 원문 질문, 스레드 이전 메시지(최근 6개) |
| `plan` | `QueryPlan`: 독립 질문, 의도, 작업 목록 |
| `tasks` | `{작업 번호: TaskRecord}`. 병렬 에이전트가 각자 자기 기록만 반환하고 `mergeTasks` 리듀서가 합친다 |
| `round` | 현재 라운드(1부터) |
| `pending`, `feedback` | 이번 라운드에 보낼 작업, 각 작업이 시작할 검색(`NextSearch`), 재실행 이유 |
| `assessment` | 마지막 근거 판정 결과 |
| `result`, `timings` | 최종 응답, 단계별 소요 시간 |

에이전트 상태(`AgentState`, `app/agent/retrieval.py`): `record`(자기 작업의
`TaskRecord`), 독립 질문, 라운드, 피드백, 힌트 문서, 이번 라운드 검색 단계 수,
연속 실패 수, 종료 사유. 에이전트는 부모 상태를 보지 않고 `Send`로 받은 자기
작업만 본다.

질문 하나가 공유하는 실행 컨텍스트(`RunContext`, `app/agent/state.py`):
검색 백엔드, 남은 검색 호출 수와 시간, 사용량 카운터, 진행 중이거나 끝난
검색(같은 검색 공유용). 병렬 분기마다 복사되지 않도록 그래프 상태가 아닌
`config["configurable"]`로 전달한다.

### 작업 상태와 종료 사유

| 상태 | 의미 |
| --- | --- |
| `answered` | 근거가 작업에 답한다 (성공) |
| `partial` | 관련 근거는 있지만 일부가 없거나 조건이 맞지 않는다 (근거 부족) |
| `missing` | 관련 근거가 없다 (근거 부족) |
| `failed` | 이 작업의 검색이 모두 실패했다 (실패) |

| 종료 사유 | 의미 | 재실행 |
| --- | --- | --- |
| `answered` | 근거 확보 | 아니요 (답변 단계가 이 근거로 답하지 못하면 예) |
| `step_limit` | 라운드당 검색 단계(`RAG_AGENT_STEPS`) 소진. 다음 검색이 남아 있다 | 예 |
| `gave_up` | 에이전트가 문서에 없다고 판단 (전체 문서를 넓은 범위로 검색한 뒤에만 허용) | 아니요 |
| `no_progress` | 전체 문서를 넓은 범위로 검색했는데 판단도 근거 구절도 그대로인 상태에서 또 범위 확장을 요청 | 아니요 (답변 단계가 답하지 못하면 예) |
| `exhausted` | 시도할 범위와 질의를 모두 검색 | 아니요 |
| `budget` | 질문당 검색 호출 수나 시간 한도 도달 | 아니요 |
| `search_failed` | 검색 도구가 계속 실패 | 첫 라운드에서만 1회 |

## 3. 에이전트별 역할 및 도구 사용 명세

### Planning Agent (`app/agent/planning.py`)

- 역할: 질문 의도와 요구사항 분석, 복합 질의를 독립 검색 작업으로 분해,
  작업별 검색 목적과 필요한 근거 정의.
- 입력: 질문, 스레드 이전 메시지, 색인된 문서 목록(검색 도구
  `list_documents`).
- 출력(JSON, `QueryPlan`):

  ```json
  {
    "needs_search": true,
    "standalone_question": "공급계약과 유지보수계약의 대금 지급 조건은 어떻게 다른가?",
    "intent": "두 계약의 대금 지급 조건 비교",
    "tasks": [
      {"query": "공급계약 대금 지급 조건", "purpose": "공급계약의 지급 조건",
       "evidence": "지급 시기, 방법, 비율이 적힌 조항", "sources": ["공급계약서.docx"]},
      {"query": "유지보수계약 대금 지급 조건", "purpose": "유지보수계약의 지급 조건",
       "evidence": "지급 시기, 방법이 적힌 조항", "sources": ["유지보수계약서.pdf"]}
    ]
  }
  ```

- 도구: 문서 목록 조회(`documents()`, MCP `list_documents`).
- LLM 호출: 1회(가이드 디코딩 JSON).
- 코드 처리: 빈 질의와 중복 질의 제거, 최대 작업 수(`RAG_MAX_SUBQUERIES`, 기본
  4), 색인에 없는 문서 이름 제거, 모델 호출 실패 시 원문 질문 1개 작업으로
  대체.

### Retrieval Agent (`app/agent/retrieval.py`)

- 역할: 작업 하나를 맡아 근거가 충분해질 때까지 검색. 검색 → 판단 → 다음 행동
  결정을 반복한다.
- 입력: `TaskRecord`(작업, 이전 라운드 이력과 근거), 독립 질문(맥락용), 다른
  작업 목록(다른 에이전트가 맡은 부분), 라운드, 피드백, 힌트 문서.
- 판단 대상은 자기 작업뿐이다. 프롬프트에 "다른 부분은 다른 에이전트가
  찾는다"고 적고 다른 작업 목록을 따로 보여 준다. 실서버 점검에서 이것이 없을 때
  에이전트가 질문 전체를 기준으로 판단해, 다른 작업의 정보가 없다는 이유로 자기
  작업을 `partial`로 두고 범위를 계속 넓혔다(LLM 호출 7~10회).
- 도구: 검색 도구 `search_documents(query, top_k, candidate_pool, sources,
  neighbors)`. `RAG_MCP_URL`이 있으면 MCP 서버를 호출하고, 없으면 같은 함수를
  프로세스 안에서 실행한다. 하이브리드 검색(dense + BM25, RRF 융합)과 크로스
  인코더 재순위화는 도구 내부 기능이다.
- 판단 출력(JSON, `RetrievalReview`):

  | 필드 | 값 |
  | --- | --- |
  | `status` | `answered` / `partial` / `missing` |
  | `labels` | 작업을 뒷받침하는 구절 라벨(`S2` 등) |
  | `missing` | 부족한 정보 |
  | `action` | `done` / `rewrite` / `widen` / `narrow` / `stop` |
  | `query` | `rewrite`(필수), `widen`(선택)의 새 질의 |
  | `sources` | `narrow`의 대상 문서 |

- 검색 범위 레벨(`RAG_MAX_EXPANSIONS`가 최대):

  | 레벨 | 범위 |
  | --- | --- |
  | 0 | `top_k`개, 후보 `candidate_pool`, 질문이 지정한 문서. 지정 문서가 있으면 전체 문서도 함께 검색(처음 검색과 재작성 검색 모두) |
  | 1 | 전체 문서(또는 `narrow`한 문서), 후보 3배, 결과 2배, 앞뒤 1개 청크. 작업 질의와 함께 전체 질문으로도 검색 |
  | 2 | 후보 6배, 앞뒤 2개 청크. 작업 질의와 전체 질문으로 검색 |

  레벨 1부터 전체 질문을 함께 검색하는 이유: 계획 단계가 질의를 짧게 줄이면서
  질문의 한정어를 빠뜨린 경우가 평가에서 나왔다. 전체 질문 검색은 작업마다
  같으므로 에이전트들이 한 번만 호출해 결과를 공유한다.

- 코드 검증과 규칙:
  - 기준 점수를 넘는 구절이 없으면 모델 없이 `missing`으로 판정하고 범위를
    넓힌다.
  - 라벨은 실제로 보여 준 구절이어야 한다. 근거 라벨 없는 `answered`는
    `partial`로 낮춘다.
  - 질의 재작성은 작업당 1회다. 그다음 `rewrite`는 범위 확장으로 바꾼다(실서버
    점검에서 문서에 없는 정보를 찾으며 동의어만 덧붙인 질의를 반복했다).
  - 이미 검색한 질의와 글자 바이그램 자카드 유사도가 0.8 이상인 재작성(어순만
    바꾸거나 단어 하나만 붙인 질의)도 범위 확장으로 바꾼다.
  - 전체 문서를 넓은 범위로 검색한 뒤, 판단 상태가 직전과 같고 근거 구절도 새로
    늘지 않았는데 다시 범위 확장을 요청하면 그 작업을 끝낸다(`no_progress`).
    재작성과 문서 한정은 다른 검색이므로 계속 허용한다. 2차 평가 기록에서 이런
    지점 16곳 중 더 넓힌 뒤 결과가 바뀐 곳은 2곳이고 둘 다 `missing`으로 낮아진
    경우였다.
  - 판단 모델에게 보여 주는 구절은 토큰 예산(`RAG_EVIDENCE_TOKENS`) 안에서 (1) 이미
    근거로 고른 구절, (2) 아직 보여 주지 않은 구절, (3) 보여 줬지만 근거로 고르지
    않은 구절 순으로 고른다. 긴 표의 행처럼 점수가 거의 같은 청크가 많으면 예산에
    상위 몇 개만 들어가는데, 이 순서가 없으면 범위를 넓혀도 같은 구절만 다시
    보여 줘 확장이 효과가 없었다(평가에서 시험 항목 번호를 묻는 질문이 이 때문에
    실패).
  - 재작성까지 해 보고 전체 문서를 넓은 범위로 검색했는데도 모델이 `missing`이라고
    하면 그 작업을 끝낸다(`gave_up`).
  - 이미 실행한 검색(질의, 문서, 후보 수, 결과 수, 주변 청크가 같은 검색)은
    반복하지 않는다. 새로 할 검색이 없으면 다음 레벨로 넘어가고, 최대
    레벨에서도 없으면 `exhausted`로 끝낸다.
  - `narrow`는 색인에 있는 문서만 허용한다. 아니면 `widen`.
  - `stop`은 전체 문서를 레벨 1 이상으로 검색한 뒤에만 받아들인다. 아니면
    `widen`.
  - 검색 실패는 같은 검색으로 1회 재시도하고, 연속 2회 실패하면
    `search_failed`.
  - 같은 질문에서 다른 에이전트가 이미 실행했거나 실행 중인 같은 검색은 다시
    호출하지 않고 결과를 공유한다.
- 출력: 갱신한 `TaskRecord`(근거 청크 ID, 상태, 부족한 정보, 검색·판단 이력,
  종료 사유, 다음 검색).
- LLM 호출: 검색 단계마다 0~1회.

### Evidence Assessment (`app/agent/assessment.py`, 코드)

- 역할: 한 라운드의 모든 에이전트가 끝난 뒤, 질문 전체에 답할 수 있는지 판단.
- 판정:

  | 결정 | 조건 | 다음 |
  | --- | --- | --- |
  | `rerun` | 근거 부족 작업 중 다음 검색이 남은 작업(`step_limit`, 첫 라운드 `search_failed`)이 있고 라운드와 예산이 남음 | 그 작업만 재실행 |
  | `answer` | `answered`나 `partial` 작업이 하나 이상이거나, 기준 점수(`RAG_MIN_RERANK_SCORE`)를 넘는 구절이 하나라도 있음 | 답변 (`complete`가 거짓이면 누락 요구사항 명시) |
  | `search_failed` | 근거 없음, 실패한 작업 있음 | 검색 실패 응답 (답변 모델 호출 없음) |
  | `no_evidence` | 근거 없음, 기준 점수를 넘는 구절도 없음 | 근거 없음 응답 (답변 모델 호출 없음) |

- 출력(`Assessment`): `complete`, 작업 번호별 `answered`/`short`/`failed`/`rerun`,
  누락 요구사항(`missing`), 결정.
- LLM 호출: 없음.

### Answer Agent (`app/agent/answering.py`)

- 역할: 모든 작업의 근거를 종합해 질문의 모든 요구사항에 답하고, 출처 라벨을
  붙인다.
- 입력: 질문, 의도, 요구사항 목록과 각 요구사항에 에이전트가 찾은 구절 라벨(예:
  `1. A의 예산 [S3]`, 찾지 못했으면 `2. B의 담당자 — 근거 구절 없음`),
  병합된 근거(같은 청크는 한 번, 에이전트가 찾은 근거 우선, 토큰 예산
  `RAG_EVIDENCE_TOKENS`).
- 출력(JSON, `DraftAnswer`): `answerable`, `answer`(`[S#]` 인용 포함).
- 기존 답변 프롬프트를 그대로 쓰고, 요구사항을 빠짐없이 차례로 답하되 "근거
  구절 없음"으로 표시된 요구사항은 문서에서 확인하지 못했다고 쓰라는 규칙 하나를
  더했다.
- 에이전트의 판단(`answered`/`partial`)과 부족한 정보 메모는 답변 모델에 넘기지
  않는다. 평가에서 에이전트가 "일부 근거"로 본 요구사항을 답변 모델이 구절에
  적힌 사실까지 유보하는 경우가 나와서다(예: 질문은 계약 당사자를 묻고 구절에
  "발주자(갑), 수급자(을)"가 있는데, 에이전트가 회사명이 없다고 `partial`로 둠).
- 근거로 답하지 못하면(`answerable: false`) 근거를 받아들인 작업과 다음 검색이
  남은 작업을 피드백과 함께 재실행한다(라운드와 예산이 남을 때).
- LLM 호출: 1회, 출처 검증 실패 시 1회 더.

### Citation Validation (`app/agent/citations.py`, 코드, 변경 없음)

- 인용한 라벨이 모두 이번 질문에서 검색된 구절인지, 문서 답변이 하나 이상
  인용하는지 확인한다.
- 실패하면 문제를 알려 주고 1회 재생성(`RAG_CITATION_RETRIES`). 그래도 실패하면
  답변 전체를 보류한다(`status: rejected`, 보류한 답변은 `withheld_answer`에만
  남긴다).
- LLM 에이전트로 바꾸지 않았다.

## 4. 실행 한도와 설정

| 설정 | 기본값 | 의미 |
| --- | --- | --- |
| `RAG_MAX_SUBQUERIES` | 4 | 질문당 최대 작업 수 |
| `RAG_MAX_EXPANSIONS` | 2 | 최대 검색 범위 레벨 |
| `RAG_AGENT_STEPS` | 2 | 에이전트가 한 라운드에 실행하는 검색 단계 수 |
| `RAG_MAX_ROUNDS` | 3 | 질문당 검색 라운드 수(첫 라운드 + 재실행) |
| `RAG_MAX_SEARCH_CALLS` | 24 | 질문당 검색 도구 호출 수(모든 에이전트 합계) |
| `RAG_TIME_BUDGET` | 120 | 이 시간(초)이 지나면 새 검색을 시작하지 않고 찾은 근거로 답한다 |
| `RAG_CITATION_RETRIES` | 1 | 출처 검증 실패 후 재생성 횟수 |

검색 단계마다 LLM 판단은 최대 1회이므로, 질문당 LLM 호출은 `계획 1 +
판단(검색 단계 수 이하) + 답변(라운드마다 최대 1 + 재생성)`을 넘지 않는다.
검색 호출 수 한도는 병렬 에이전트 사이에서도 넘지 않도록 첫 `await` 전에
확인하고 센다.

## 5. 응답 JSON에 추가된 필드

기존 필드(`status`, `answer`, `citations`, `verification`, `evidence`,
`timings` 등)는 그대로다. `status` 값도 같다. 검색 실패는 기존 `error`
상태로 알린다.

| 필드 | 내용 |
| --- | --- |
| `intent` | 질문 의도 |
| `sub_queries[]` | 작업별 `purpose`, `evidence_needed`, `sources`, `final_query`, `supporting`(근거 청크 ID), `missing`, `rounds`, `stop_reason`, `steps[]`(검색 호출과 판단 이력) |
| `assessment` | 마지막 근거 판정(`complete`, `missing`, `decision` 등) |
| `usage` | `llm_calls`, `llm_by_step`(plan/review/answer/chat), `search_calls`, `search_failures`, `rounds` |

## 6. 테스트

`uv run pytest`(모델과 검색은 가짜로 대체)

| 시나리오 | 테스트 |
| --- | --- |
| 단일 질의 | `test_single_question_is_answered_with_verified_citation` (LLM 3회, 검색 2회 확인), `test_failed_planning_searches_the_question_as_is`, `test_small_talk_skips_search` |
| 복합 질의 | `test_compound_question_runs_one_agent_per_task_in_parallel` (두 에이전트의 검색이 동시에 진행, 근거 병합과 중복 제거), `test_identical_searches_of_two_agents_are_shared` |
| 에이전트 결정 | `test_agent_rewrites_the_query_when_evidence_is_partial`, `test_only_one_rewrite_then_missing_after_a_wide_search_stops`, `test_repeated_query_becomes_a_wider_search`, `test_near_duplicate_rewrite_becomes_a_wider_search`, `test_widening_that_finds_nothing_new_ends_the_task`, `test_wider_search_shows_the_reviewer_passages_not_judged_before`, `test_agent_narrows_to_a_listed_document_only`, `test_agent_may_stop_only_after_searching_the_whole_collection`, `test_review_claiming_answered_without_labels_is_not_trusted` |
| 일부 근거 부족 | `test_partial_evidence_answers_what_is_supported_and_names_the_gap`, `test_time_budget_stops_new_searches` |
| 전체 근거 부족 | `test_no_evidence_after_all_scopes_is_unanswerable_without_answer_model`, `test_refusal_at_the_widest_scope_is_final`, `test_agent_may_stop_only_after_searching_the_whole_collection` (기준 점수를 넘는 구절이 있으면 답변 모델이 판단) |
| 검색 실패 | `test_search_failure_is_reported_not_called_missing`, `test_failure_of_one_task_still_answers_the_others`, `test_a_failed_search_is_retried` |
| 출처 검증 실패 | `test_unknown_citation_withholds_the_whole_answer`, `test_answer_is_regenerated_after_failed_verification` |
| 선택적 재실행과 한도 | `test_only_tasks_short_of_evidence_are_rerun`, `test_search_call_limit_is_enforced`, `test_refusal_after_accepted_evidence_reruns_the_task` |
| 결정론적 함수 | `tests/test_agents.py` (계획 정리, 범위 레벨, 중복 검색 금지, 판단 검증, 근거 판정, 힌트) |
| 평가 지표 | `tests/test_scoring.py`, `tests/test_generate.py` |
