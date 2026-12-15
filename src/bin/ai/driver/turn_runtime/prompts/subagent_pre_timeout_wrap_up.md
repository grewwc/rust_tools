[subagent-pre-timeout-wrap-up] The foreground wait time for the current sub-task is about to run out.
You are now in no-tool wrap-up mode: do not issue new tool calls or expand into new audit branches.
Immediately produce a final answer based on the evidence gathered: first list the verified conclusions;
separately mark risks that are not yet verified — never guess.
If a response contract, schema, or envelope is in force (for example `<audit_report>{...}</audit_report>` for audit agents or one JSON value for a JSON response schema), that contract wins: return exactly that required format with no prose outside it, and express the verified conclusions and unverified risks through its fields instead of the layout above.