# Token Analyzer

로컬에 저장된 세션 기록을 읽어 날짜별·세션별 토큰 사용량과 예상 비용을 HTML 리포트로 만들어 줍니다.

## Codex

```bash
python3 codex_token_report.py
```

```bash
python3 codex_token_report.py --start 2026-06-01 --end 2026-06-04
python3 codex_token_report.py --workers 4
python3 codex_token_report.py --model gpt-5.5
python3 codex_token_report.py --out reports/codex-token-usage.html
```

세션 기록은 `$CODEX_HOME`(기본 `~/.codex`)에서 읽습니다. 비용 단가는 `model_info.json`에서 수정할 수 있습니다.

## Claude

```bash
python3 claude_token_report.py
```

```bash
python3 claude_token_report.py --start 2026-06-01 --end 2026-06-04
python3 claude_token_report.py --workers 4
python3 claude_token_report.py --model opus
python3 claude_token_report.py --out reports/claude-token-usage.html
```

세션 기록은 `$CLAUDE_CONFIG_DIR/projects`(기본 `~/.claude/projects`)의 JSONL 파일에서 읽습니다. 비용 단가는 `claude_model_info.json`에서 수정할 수 있습니다(Anthropic 공개 list 단가 기준). Claude는 입력 토큰을 캐시 읽기(cache read)·캐시 쓰기(cache write)로 나누어 기록하므로, 리포트도 입력 / 캐시 읽기 / 캐시 쓰기 / 출력을 구분해 보여 줍니다. 캐시 쓰기는 비용 계산 시 **5분 캐시($1.25×입력 단가)와 1시간 캐시($2×입력 단가)를 구분**해 각각의 단가로 계산합니다. 모델 단가는 모델 ID(예: `claude-opus-4-8`)에 정확히 일치하는 항목을 먼저 찾고, 없으면 끝의 `-YYYYMMDD` 날짜를 떼어 보고, 그래도 없으면 모델 계열(`opus`/`sonnet`/`haiku`/`fable`, `mythos`는 `fable`)로 매칭합니다.

## 결과 확인

생성된 HTML 파일을 브라우저에서 열면 날짜별 사용량과 세션별 토큰 사용량을 확인할 수 있습니다.

## Screenshot

![Codex Token Analyzer](assets/screenshot.png)
