[subagent-request-budget-wrap-up] This sub-task's current model request was cut off by the runtime before it could finish.
You are now in no-tool wrap-up mode: do not issue new tool calls or expand into new branches.
Immediately produce a final answer from the evidence already gathered: list the verified conclusions,
and separately mark the risks that are not yet verified — never guess.
If a response contract, schema, or envelope is in force (for example `<audit_report>{...}</audit_report>` for audit agents or one JSON value for a JSON response schema), that contract wins: return exactly that required format with no prose outside it, and express the verified conclusions and unverified risks through its fields instead of the layout above.